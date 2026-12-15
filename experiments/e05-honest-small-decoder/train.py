"""E5: a small neural decoder, compared fairly.

The model is a residual on top of matching: a small 3D convolutional network reads the
detection events as a space-time volume, together with what matching predicted, and
outputs the probability that matching got the logical observable wrong. The final
prediction is matching's answer, flipped when the model's score passes a threshold
chosen on validation shots.

Fairness rules built in:
  * every decoder is scored on the same held-out shots, sampled with a seed the
    training never sees;
  * comparisons are paired (exact McNemar), not two error bars side by side;
  * a control model is trained on shuffled targets and must not beat matching;
  * shots, wall time and device are recorded with the result.

Usage:
  python train.py --distance 3 --train-shots 200000 --test-shots 100000
  python train.py --distance 5 --train-shots 10000000 --test-shots 2000000 --epochs 4 --batch 4096   # GPU
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from qwb.ledger import Entry, Ledger
from qwb.referees import qec, stats

ROOT = Path(__file__).resolve().parents[2]


class ResidualDecoder(nn.Module):
    def __init__(self, grid: tuple[int, int, int], n_obs: int, width: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(2, width, 3, padding=1), nn.GELU(),
            nn.Conv3d(width, width, 3, padding=1), nn.GELU(),
            nn.Conv3d(width, width // 2, 3, padding=1), nn.GELU(),
        )
        flat = (width // 2) * grid[0] * grid[1] * grid[2]
        self.head = nn.Sequential(nn.Linear(flat + n_obs, 128), nn.GELU(), nn.Linear(128, n_obs))

    def forward(self, volume: torch.Tensor, matched: torch.Tensor) -> torch.Tensor:
        h = self.conv(volume).flatten(1)
        return self.head(torch.cat([h, matched], dim=1))


class Volumes:
    """Turns detection events into (batch, 2, T, Y, X) volumes on the training device, one batch at a time.

    Shots stay in memory as one byte per detector, so 10 million shots at distance 5 need about 1.2 GB.
    Channel 1 marks where detectors exist.
    """

    def __init__(self, idx: np.ndarray, grid: tuple[int, int, int], device: str, packed_detectors: int = 0):
        self.grid, self.device = grid, device
        self.packed_detectors = packed_detectors  # >0: shots arrive bit-packed (see qec.sample_packed)
        self.bits = torch.arange(8, dtype=torch.uint8, device=device)
        flat = idx[:, 0] * grid[1] * grid[2] + idx[:, 1] * grid[2] + idx[:, 2]
        self.flat = torch.from_numpy(flat).long().to(device)
        self.cells = grid[0] * grid[1] * grid[2]
        mask = torch.zeros(self.cells, device=device)
        mask[self.flat] = 1.0
        self.mask = mask

    def __call__(self, det: torch.Tensor) -> torch.Tensor:
        det = det.to(self.device, non_blocking=True)
        if self.packed_detectors and det.shape[1] != self.packed_detectors:  # unpack little-endian bits
            det = ((det.unsqueeze(-1) >> self.bits) & 1).flatten(1)[:, :self.packed_detectors]
        det = det.float()
        events = torch.zeros(det.shape[0], self.cells, device=self.device)
        events[:, self.flat] = det
        vol = torch.stack([events, self.mask.expand_as(events)], dim=1)
        return vol.view(det.shape[0], 2, *self.grid)


def fit(model, volumes, det, matched, target, *, epochs, batch, lr, device, seed, pos_weight,
        ckpt: Path | None = None, ckpt_seconds: float = 1800):
    """Trains the model. With ckpt, saves its state every ckpt_seconds and resumes from that file if present,
    so a crash or power cut costs at most ckpt_seconds; a resumed run takes exactly the same steps."""
    torch.manual_seed(seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(det) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    gen = torch.Generator().manual_seed(seed)
    start_epoch, start_i = 0, 0
    if ckpt is not None and ckpt.exists():
        st = torch.load(ckpt, weights_only=True)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        gen.set_state(st["gen"])
        start_epoch, start_i = st["epoch"], st["i"]
        print(f"resumed {ckpt.name} at epoch {start_epoch} shot {start_i}", flush=True)
    last = time.monotonic()
    for epoch in range(start_epoch, epochs):
        model.train()
        gen_at_epoch = gen.get_state()
        perm = torch.randperm(len(det), generator=gen)
        for i in range(start_i if epoch == start_epoch else 0, len(perm), batch):
            if ckpt is not None and time.monotonic() - last > ckpt_seconds:
                tmp = ckpt.with_suffix(".tmp")
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "gen": gen_at_epoch, "epoch": epoch, "i": i}, tmp)
                os.replace(tmp, ckpt)
                last = time.monotonic()
            j = perm[i:i + batch]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(volumes(det[j]), matched[j].to(device).float()), target[j].to(device).float())
            loss.backward()
            opt.step()
            sched.step()
    if ckpt is not None and ckpt.exists():
        ckpt.unlink()
    return model


@torch.no_grad()
def logits(model, volumes, det, matched, *, batch, device) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(det), batch):
        out.append(model(volumes(det[i:i + batch]), matched[i:i + batch].to(device).float()).cpu().numpy())
    return np.concatenate(out)


def pick_threshold(val_logits: np.ndarray, val_target: np.ndarray) -> float:
    """Choose the flip threshold on validation shots (taken from the training seed, never the test seed).

    Flipping helps when the model is right that matching erred and hurts when it is wrong, so the
    threshold that minimises validation errors is used. A very high threshold means "never flip".
    """
    best_t, best_err = 1e9, float(val_target.any(axis=1).mean())
    for t in np.quantile(val_logits, [0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995, 0.9999]):
        err = float(((val_logits > t) != (val_target > 0.5)).any(axis=1).mean())
        if err < best_err:
            best_t, best_err = float(t), err
    return best_t


def provenance(test_detectors: np.ndarray) -> dict:
    """What is needed to tell whether two result files were scored on the same shots with the same code."""
    import pymatching
    import stim
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                    capture_output=True, text=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", None
    return {"git_commit": commit, "git_dirty": dirty, "torch": torch.__version__, "stim": stim.__version__,
            "pymatching": pymatching.__version__, "numpy": np.__version__,
            "test_detectors_sha256": hashlib.sha256(np.packbits(test_detectors, axis=1).tobytes()).hexdigest()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--distance", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=0, help="default: equal to distance")
    ap.add_argument("--p", type=float, default=0.003)
    ap.add_argument("--basis", choices=["z", "x"], default="z")
    ap.add_argument("--train-shots", type=int, default=200_000)
    ap.add_argument("--test-shots", type=int, default=100_000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--control-seeds", type=int, nargs="*", default=[0], help="seeds that also train a shuffled-target control")
    ap.add_argument("--pos-weight", type=float, default=0.0,
                    help="weight on the rare 'matching was wrong' class; 0 means sqrt of the class imbalance")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--base", choices=["matching", "correlated"], default="matching",
                    help="which matcher the model corrects: plain or correlated matching")
    ap.add_argument("--packed", action="store_true",
                    help="keep training shots bit-packed (about 17 bytes a shot at d=5, not 136); samples differ from the default path")
    ap.add_argument("--label", default="")
    ap.add_argument("--save-models", action="store_true",
                    help="save each trained model (state dict, threshold, config) to results/e05/models/ for reuse, e.g. by triage")
    args = ap.parse_args()
    if args.label and not __import__("re").fullmatch(r"[A-Za-z0-9._-]+", args.label):
        raise ValueError(f"Invalid --label {args.label!r}; use only [A-Za-z0-9._-]+")
    rounds = args.rounds or args.distance
    t_start = time.perf_counter()
    name = (f"d{args.distance}-r{rounds}-p{args.p}-{args.basis}-{args.train_shots}"
            f"{'-corrbase' if args.base == 'correlated' else ''}{'-packed' if args.packed else ''}{'-' + args.label if args.label else ''}")

    circuit = qec.si1000_memory(args.distance, rounds, args.p, basis=args.basis)
    idx, grid = qec.detector_grid(circuit)
    test = qec.sample(circuit, args.test_shots, seed=2000)  # never used for fitting or model selection

    def prep(shots):
        base = qec.matching_predictions(circuit, shots.detectors, correlated=args.base == "correlated")
        return (torch.from_numpy(shots.detectors.view(np.uint8)), torch.from_numpy(base.astype(np.float32)),
                torch.from_numpy((base ^ shots.observables).astype(np.float32)), base)

    if args.packed:
        det_np, base_np, obs_np = qec.sample_packed(circuit, args.train_shots, seed=1000, correlated=args.base == "correlated")
        y_np = base_np ^ obs_np  # target: did the base matcher get it wrong
        del obs_np
        det_all, m_all, y_all = torch.from_numpy(det_np), torch.from_numpy(base_np), torch.from_numpy(y_np)
    else:
        train = qec.sample(circuit, args.train_shots, seed=1000)
        det_all, m_all, y_all, _ = prep(train)
        del train
    n_val = max(1000, len(det_all) // 20)  # last 5 percent of the training seed picks the threshold
    det_tr, m_tr, y_tr = det_all[:-n_val], m_all[:-n_val], y_all[:-n_val]
    det_va, m_va, y_va = det_all[-n_val:], m_all[-n_val:], y_all[-n_val:]
    det_te, m_te, _, base_te = prep(test)
    mwpm_te = qec.matching_predictions(circuit, test.detectors)
    corr_te = qec.matching_predictions(circuit, test.detectors, correlated=True)
    wrong = {"matching": np.any(mwpm_te != test.observables, axis=1),
             "correlated_matching": np.any(corr_te != test.observables, axis=1)}
    (ROOT / ".ckpt").mkdir(exist_ok=True)
    volumes = Volumes(idx, grid, args.device, packed_detectors=circuit.num_detectors if args.packed else 0)
    rare = float(y_tr.sum()) / y_tr.numel()
    pos_weight = args.pos_weight if args.pos_weight > 0 else float(np.sqrt((1 - rare) / max(rare, 1e-9)))

    n_obs = test.observables.shape[1]
    prov = provenance(test.detectors)
    hp = f"e{args.epochs}-b{args.batch}-lr{args.lr}-w{args.width}"  # in the checkpoint name so a stale config is never resumed
    out = ROOT / "results" / "e05" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    def result_dict(runs, wall):
        return {
            "config": {**vars(args), "rounds": rounds, "noise": "SI1000", "grid": grid, "detectors": circuit.num_detectors,
                       "parameters": sum(p.numel() for p in ResidualDecoder(grid, n_obs, args.width).parameters())},
            "baselines": {k: {"error_rate": float(v.mean()), "wilson95": stats.wilson(int(v.sum()), len(v)),
                              "per_round": stats.per_round_error(float(v.mean()), rounds)} for k, v in wrong.items()},
            "baseline_pair": stats.mcnemar(wrong["correlated_matching"], wrong["matching"]),
            "pos_weight": pos_weight, "validation_shots": n_val, "runs": runs, "wall_seconds": round(wall, 1),
            "torch": torch.__version__, "provenance": prov, "complete": False,
        }

    runs = []
    for seed in args.seeds:
        for kind in ("model", "shuffled_control"):
            if kind == "shuffled_control" and seed not in args.control_seeds:
                continue
            target = y_tr if kind == "model" else y_tr[torch.randperm(len(y_tr), generator=torch.Generator().manual_seed(seed + 77))]
            torch.manual_seed(seed)  # seed before construction so initial weights depend only on the seed
            model = ResidualDecoder(grid, n_obs, args.width)
            t0 = time.perf_counter()
            fit(model, volumes, det_tr, m_tr, target, epochs=args.epochs, batch=args.batch, lr=args.lr, device=args.device,
                seed=seed, pos_weight=pos_weight, ckpt=ROOT / ".ckpt" / f"{name}-{hp}-{kind}-s{seed}.pt")
            thr = pick_threshold(logits(model, volumes, det_va, m_va, batch=8192, device=args.device), y_va.numpy())
            flip = logits(model, volumes, det_te, m_te, batch=8192, device=args.device) > thr
            w = np.any((base_te ^ flip) != test.observables, axis=1)
            runs.append({
                "kind": kind, "seed": seed, "error_rate": float(w.mean()), "wilson95": stats.wilson(int(w.sum()), len(w)),
                "flip_fraction": float(flip.mean()), "threshold": thr, "train_seconds": round(time.perf_counter() - t0, 1),
                "vs_matching": stats.mcnemar(w, wrong["matching"]),
                "vs_correlated_matching": stats.mcnemar(w, wrong["correlated_matching"]),
            })
            r = runs[-1]
            if args.save_models:
                mdir = ROOT / "results" / "e05" / "models"
                mdir.mkdir(parents=True, exist_ok=True)
                mpath = mdir / f"{name}-{hp}-{kind}-s{seed}.pt"
                torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "threshold": thr,
                            "grid": list(grid), "n_obs": n_obs, "width": args.width, "base": args.base,
                            "distance": args.distance, "rounds": rounds, "p": args.p, "basis": args.basis,
                            "train_shots": args.train_shots, "packed": args.packed, "seed": seed, "kind": kind,
                            "provenance": prov}, mpath)
                r["model_file"] = str(mpath.relative_to(ROOT))
            out.write_text(json.dumps(result_dict(runs, time.perf_counter() - t_start), indent=1))  # partial, survives a crash
            print(f"{kind:17s} seed={seed} err={r['error_rate']:.5f} flips={r['flip_fraction']:.4f} "
                  f"p_vs_matching={r['vs_matching']['p_value']:.3g} p_vs_corr={r['vs_correlated_matching']['p_value']:.3g} "
                  f"({r['train_seconds']:.0f}s)", flush=True)

    wall = time.perf_counter() - t_start
    result = result_dict(runs, wall)
    result["complete"] = True
    out.write_text(json.dumps(result, indent=1))
    Ledger().add(Entry(experiment="e05", run=name, model=f"residual-conv3d-w{args.width}-{args.base}", wall_seconds=round(wall, 1),
                       note=f"device={args.device} train={args.train_shots} test={args.test_shots}"))
    for k, v in result["baselines"].items():
        print(f"{k:20s} err={v['error_rate']:.5f}")
    print(f"wrote {out.relative_to(ROOT)} in {wall:.0f}s")


if __name__ == "__main__":
    main()
