"""E6 Model A: Zero-shot vs. fine-tuned E5 Residual 3D CNN on real Google Willow data.

Pretrains on synthetic shots sampled from Willow's hardware .dem, evaluates zero-shot
on the held-out Willow test split, then fine-tunes on the Willow train split across
multiple seeds plus a shuffled-target control.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pymatching
import torch
from torch import nn
from willow_data import load_willow_folder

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
    def __init__(self, idx: np.ndarray, grid: tuple[int, int, int], device: str):
        self.grid, self.device = grid, device
        flat = idx[:, 0] * grid[1] * grid[2] + idx[:, 1] * grid[2] + idx[:, 2]
        self.flat = torch.from_numpy(flat).long().to(device)
        self.cells = grid[0] * grid[1] * grid[2]
        mask = torch.zeros(self.cells, device=device)
        mask[self.flat] = 1.0
        self.mask = mask

    def __call__(self, det: torch.Tensor) -> torch.Tensor:
        det = det.to(self.device, non_blocking=True).float()
        events = torch.zeros(det.shape[0], self.cells, device=self.device)
        events[:, self.flat] = det
        vol = torch.stack([events, self.mask.expand_as(events)], dim=1)
        return vol.view(det.shape[0], 2, *self.grid)


def fit_epochs(model, volumes, det, matched, target, *, epochs, batch, lr, device, seed, pos_weight):
    torch.manual_seed(seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = max(1, epochs * ((len(det) + batch - 1) // batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(det), generator=gen)
        for i in range(0, len(perm), batch):
            j = perm[i : i + batch]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(volumes(det[j]), matched[j].to(device).float()), target[j].to(device).float())
            loss.backward()
            opt.step()
            sched.step()
    return model


@torch.no_grad()
def logits(model, volumes, det, matched, *, batch, device) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(det), batch):
        out.append(model(volumes(det[i : i + batch]), matched[i : i + batch].to(device).float()).cpu().numpy())
    return np.concatenate(out)


def pick_threshold(val_logits: np.ndarray, val_target: np.ndarray) -> float:
    best_t, best_err = 1e9, float(val_target.any(axis=1).mean())
    for t in np.quantile(val_logits, [0.85, 0.90, 0.94, 0.96, 0.97, 0.98, 0.99, 0.995, 0.999]):
        err = float(((val_logits > t) != (val_target > 0.5)).any(axis=1).mean())
        if err < best_err:
            best_t, best_err = float(t), err
    return best_t


def _decode(dem, det: np.ndarray, *, correlated: bool) -> np.ndarray:
    m = pymatching.Matching.from_detector_error_model(dem, enable_correlations=correlated)
    kw = {"enable_correlations": True} if correlated else {}
    return m.decode_batch(det, **kw).astype(bool)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, required=True)
    ap.add_argument("--pretrain-shots", type=int, default=2_000_000)
    ap.add_argument("--pretrain-epochs", type=int, default=4)
    ap.add_argument("--ft-epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--ft-lr", type=float, default=5e-4)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    t_start = time.perf_counter()
    split = load_willow_folder(args.folder)
    idx, grid = qec.detector_grid(split.circuit)
    n_obs = split.obs_test.shape[1]
    volumes = Volumes(idx, grid, args.device)

    # Baselines on held-out Willow test split
    mwpm_te = _decode(split.dem, split.det_test, correlated=False)
    corr_te = _decode(split.dem, split.det_test, correlated=True)
    wrong_base = {
        "matching": np.any(mwpm_te != split.obs_test, axis=1),
        "correlated_matching": np.any(corr_te != split.obs_test, axis=1),
    }

    # Real Willow train/val tensors
    m_tr_np = _decode(split.dem, split.det_train, correlated=False)
    m_va_np = _decode(split.dem, split.det_val, correlated=False)
    det_tr = torch.from_numpy(split.det_train.astype(np.uint8))
    m_tr = torch.from_numpy(m_tr_np.astype(np.float32))
    y_tr = torch.from_numpy((m_tr_np ^ split.obs_train).astype(np.float32))
    det_va = torch.from_numpy(split.det_val.astype(np.uint8))
    m_va = torch.from_numpy(m_va_np.astype(np.float32))
    y_va_np = (m_va_np ^ split.obs_val).astype(np.float32)
    det_te = torch.from_numpy(split.det_test.astype(np.uint8))
    m_te = torch.from_numpy(mwpm_te.astype(np.float32))

    # Pretrain on synthetic shots from Willow's .dem
    sampler = split.dem.compile_sampler(seed=1000)
    syn_det, syn_obs, _ = sampler.sample(args.pretrain_shots)
    syn_m = _decode(split.dem, syn_det, correlated=False)
    syn_y = syn_m ^ syn_obs
    rare_syn = float(syn_y.mean())
    pw_syn = float(np.sqrt((1 - rare_syn) / max(rare_syn, 1e-9)))

    t_pre = time.perf_counter()
    pre_model = ResidualDecoder(grid, n_obs, args.width)
    fit_epochs(
        pre_model,
        volumes,
        torch.from_numpy(syn_det.astype(np.uint8)),
        torch.from_numpy(syn_m.astype(np.float32)),
        torch.from_numpy(syn_y.astype(np.float32)),
        epochs=args.pretrain_epochs,
        batch=args.batch,
        lr=args.lr,
        device=args.device,
        seed=0,
        pos_weight=pw_syn,
    )
    pre_sec = round(time.perf_counter() - t_pre, 1)
    del syn_det, syn_obs, syn_m, syn_y

    # Zero-shot evaluation on held-out Willow test split
    zs_thr = pick_threshold(logits(pre_model, volumes, det_va, m_va, batch=2048, device=args.device), y_va_np)
    zs_flip = logits(pre_model, volumes, det_te, m_te, batch=2048, device=args.device) > zs_thr
    w_zs = np.any((mwpm_te ^ zs_flip) != split.obs_test, axis=1)
    zero_shot = {
        "error_rate": float(w_zs.mean()),
        "errors": int(w_zs.sum()),
        "wilson95": stats.wilson(int(w_zs.sum()), len(w_zs)),
        "flip_fraction": float(zs_flip.mean()),
        "pretrain_seconds": pre_sec,
        "vs_matching": stats.mcnemar(w_zs, wrong_base["matching"]),
        "vs_correlated_matching": stats.mcnemar(w_zs, wrong_base["correlated_matching"]),
    }
    print(
        f"zero_shot         err={zero_shot['error_rate']:.5f} flips={zero_shot['flip_fraction']:.4f} "
        f"p_vs_m={zero_shot['vs_matching']['p_value']:.3g} p_vs_c={zero_shot['vs_correlated_matching']['p_value']:.3g} ({pre_sec}s)",
        flush=True,
    )

    # Fine-tune on real Willow train split (seeds + shuffled control on seed 0)
    rare_real = float(y_tr.mean())
    pw_real = float(np.sqrt((1 - rare_real) / max(rare_real, 1e-9)))
    runs = []
    for seed in args.seeds:
        for kind in ("finetuned", "shuffled_control"):
            if kind == "shuffled_control" and seed != args.seeds[0]:
                continue
            model = copy.deepcopy(pre_model)
            target = (
                y_tr
                if kind == "finetuned"
                else y_tr[torch.randperm(len(y_tr), generator=torch.Generator().manual_seed(seed + 77))]
            )
            t0 = time.perf_counter()
            fit_epochs(
                model,
                volumes,
                det_tr,
                m_tr,
                target,
                epochs=args.ft_epochs,
                batch=256,
                lr=args.ft_lr,
                device=args.device,
                seed=seed,
                pos_weight=pw_real,
            )
            thr = pick_threshold(logits(model, volumes, det_va, m_va, batch=2048, device=args.device), y_va_np)
            flip = logits(model, volumes, det_te, m_te, batch=2048, device=args.device) > thr
            w = np.any((mwpm_te ^ flip) != split.obs_test, axis=1)
            r = {
                "kind": kind,
                "seed": seed,
                "error_rate": float(w.mean()),
                "errors": int(w.sum()),
                "wilson95": stats.wilson(int(w.sum()), len(w)),
                "flip_fraction": float(flip.mean()),
                "ft_seconds": round(time.perf_counter() - t0, 1),
                "vs_matching": stats.mcnemar(w, wrong_base["matching"]),
                "vs_correlated_matching": stats.mcnemar(w, wrong_base["correlated_matching"]),
                "vs_zero_shot": stats.mcnemar(w, w_zs),
            }
            runs.append(r)
            print(
                f"{kind:17s} seed={seed} err={r['error_rate']:.5f} flips={r['flip_fraction']:.4f} "
                f"p_vs_m={r['vs_matching']['p_value']:.3g} p_vs_zs={r['vs_zero_shot']['p_value']:.3g} ({r['ft_seconds']}s)",
                flush=True,
            )

    wall = time.perf_counter() - t_start
    out_name = f"willow-{split.name}-residual" + (f"-{args.label}" if args.label else "")
    out = ROOT / "results" / "e06" / f"{out_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": split.name,
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "grid": grid,
        "parameters": sum(p.numel() for p in pre_model.parameters()),
        "baselines": {
            k: {"error_rate": float(v.mean()), "errors": int(v.sum()), "wilson95": stats.wilson(int(v.sum()), len(v))}
            for k, v in wrong_base.items()
        },
        "zero_shot": zero_shot,
        "runs": runs,
        "wall_seconds": round(wall, 1),
    }
    out.write_text(json.dumps(payload, indent=1))
    Ledger().add(
        Entry(
            experiment="e06",
            run=out_name,
            model=f"residual-conv3d-w{args.width}",
            wall_seconds=round(wall, 1),
            note=f"device={args.device} pretrain={args.pretrain_shots} willow_tr={len(det_tr)}",
        )
    )
    print(f"wrote {out.relative_to(ROOT)} in {wall:.1f}s", flush=True)


if __name__ == "__main__":
    main()
