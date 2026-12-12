"""E6 Part 2: Zero-shot vs. fine-tuned NTU AlphaQubitV2 (d7.pth) on real Google Willow d=7 data."""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pymatching
import torch
from torch import nn

from qwb.ledger import Entry, Ledger
from qwb.referees import stats

ROOT = Path(__file__).resolve().parents[2]


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def _save_torch_atomic(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _load_ntu_classes(ntu_dir: Path) -> tuple[Any, Any]:
    ntu_str = str(ntu_dir.resolve())
    if ntu_str not in sys.path:
        sys.path.insert(0, ntu_str)
    from transformer import AlphaQubitV2, FullMapper

    return AlphaQubitV2, FullMapper


class _Coord3Proxy:
    def __init__(self, circuit):
        self._c = circuit

    def get_detector_coordinates(self):
        # Multiply x, y by 2 so FullMapper's round(y/2), round(x/2) preserves integer Willow coordinates
        return {k: [v[0] * 2.0, v[1] * 2.0, v[2]] for k, v in self._c.get_detector_coordinates().items()}


def build_willow_mapper(full_mapper_cls: Any, circuit: Any, d: int, rounds: int) -> Any:
    """Create a FullMapper initialized directly from a Willow Stim circuit's detector coordinates."""

    class WillowMapper(full_mapper_cls):
        def __init__(self, _circuit, _d: int, _rounds: int):
            nn.Module.__init__(self)
            self.d = _d
            self.rounds = _rounds
            self.circuit = _Coord3Proxy(_circuit)
            self.mapping_info = self._build_full_mapping()
            self.register_buffer("gather_z", self.mapping_info.gather_z)
            self.register_buffer("valid_z", self.mapping_info.valid_z)
            self.register_buffer("z_neighbors", self.mapping_info.z_neighbors)
            self.register_buffer("z_hint_neighbors", self.mapping_info.z_hint_neighbors)
            self.register_buffer("gather_x", self.mapping_info.gather_x)
            self.register_buffer("valid_x", self.mapping_info.valid_x)
            self.register_buffer("x_neighbors", self.mapping_info.x_neighbors)
            self.register_buffer("x_hint_neighbors", self.mapping_info.x_hint_neighbors)

    return WillowMapper(circuit, d, rounds)


def _decode_matching(dem, det: np.ndarray, *, correlated: bool) -> np.ndarray:
    m = pymatching.Matching.from_detector_error_model(dem, enable_correlations=correlated)
    kw = {"enable_correlations": True} if correlated else {}
    return m.decode_batch(det, **kw).astype(bool)


@torch.no_grad()
def predict_probs(model: nn.Module, det: np.ndarray, *, batch: int, device: str) -> np.ndarray:
    model.eval()
    out = []
    use_amp = device.startswith("cuda")
    for i in range(0, len(det), batch):
        x = torch.from_numpy(det[i : i + batch].astype(np.float32)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x)
            if logits.dim() > 1:
                logits = logits[:, -1]
        out.append(logits.float().cpu().numpy())
    return np.concatenate(out)


def load_ntu_model(alphaqubit_cls: Any, mapper: Any, ckpt_path: Path, device: str) -> nn.Module:
    model = alphaqubit_cls(mapper, d_model=512, n_heads=8).to(device)
    # External NTU Hugging Face checkpoint (d7.pth) requires weights_only=False; only load trusted weights.
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state", ckpt)
    cleaned = {
        k.replace("_orig_mod.", "").replace("module.", ""): v
        for k, v in state.items()
        if not any(
            buf in k
            for buf in (
                "gather_z", "valid_z", "z_neighbors", "z_hint_neighbors",
                "gather_x", "valid_x", "x_neighbors", "x_hint_neighbors",
                "spatial_coords",
            )
        )
    }
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    print(f"loaded {ckpt_path.name}: missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    return model


def finetune_one(
    base_model: nn.Module,
    det_tr: np.ndarray,
    obs_tr: np.ndarray,
    det_va: np.ndarray,
    obs_va: np.ndarray,
    *,
    epochs: int,
    batch: int,
    lr: float,
    device: str,
    seed: int,
    ckpt_path: Path | None = None,
    eval_batch: int = 256,
) -> tuple[nn.Module, float, float]:
    torch.manual_seed(seed)
    model = copy.deepcopy(base_model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = max(1, epochs * ((len(det_tr) + batch - 1) // batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    loss_fn = nn.BCEWithLogitsLoss()
    use_amp = device.startswith("cuda")
    gen = torch.Generator().manual_seed(seed)

    start_ep = 0
    best_va_err = 1.0
    best_state = copy.deepcopy(model.state_dict())
    prior_seconds = 0.0
    y_va = obs_va[:, 0].astype(bool)

    if ckpt_path is not None and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        start_ep = int(ckpt["epoch"])
        model.load_state_dict(ckpt["model_state"])
        opt.load_state_dict(ckpt["opt_state"])
        sched.load_state_dict(ckpt["sched_state"])
        gen.set_state(ckpt["gen_state"].cpu())
        best_va_err = float(ckpt["best_va_err"])
        best_state = ckpt["best_state"]
        prior_seconds = float(ckpt["run_seconds"])
        print(
            f"  resumed {ckpt_path.name} at ep {start_ep}/{epochs} "
            f"(best_va={best_va_err:.5f}, prior={prior_seconds:.1f}s)",
            flush=True,
        )

    t_loop_start = time.perf_counter()
    for ep in range(start_ep, epochs):
        model.train()
        perm = torch.randperm(len(det_tr), generator=gen).numpy()
        for i in range(0, len(perm), batch):
            j = perm[i : i + batch]
            x = torch.from_numpy(det_tr[j].astype(np.float32)).to(device)
            y = torch.from_numpy(obs_tr[j, 0].astype(np.float32)).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
                if logits.dim() > 1:
                    logits = logits[:, -1]
                loss = loss_fn(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        va_logits = predict_probs(model, det_va, batch=eval_batch, device=device)
        va_err = float(((va_logits >= 0) != y_va).mean())
        if va_err < best_va_err:
            best_va_err = va_err
            best_state = copy.deepcopy(model.state_dict())
        run_seconds = prior_seconds + (time.perf_counter() - t_loop_start)
        if ckpt_path is not None:
            _save_torch_atomic(
                ckpt_path,
                {
                    "epoch": ep + 1,
                    "model_state": model.state_dict(),
                    "opt_state": opt.state_dict(),
                    "sched_state": sched.state_dict(),
                    "gen_state": gen.get_state().cpu(),
                    "best_va_err": best_va_err,
                    "best_state": best_state,
                    "run_seconds": run_seconds,
                },
            )
        print(
            f"  ep {ep + 1}/{epochs} val_err={va_err:.5f} (best={best_va_err:.5f}, elapsed={run_seconds:.1f}s)",
            flush=True,
        )

    total_seconds = prior_seconds + (time.perf_counter() - t_loop_start)
    model.load_state_dict(best_state)
    return model, best_va_err, total_seconds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, default=ROOT / ".data" / "ntu-checkpoints" / "d7.pth")
    ap.add_argument("--ntu-dir", type=Path, default=ROOT / ".data" / "ntu-decoder" / "codes" / "Surface")
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--d", type=int, default=7)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--eval-batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--label", default="d7-z-r10")
    ap.add_argument("--no-ledger", action="store_true")
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.label):
        raise ValueError(f"Invalid --label {args.label!r}; use only [A-Za-z0-9._-]+")

    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        gpu_name = torch.cuda.get_device_name(0)
    else:
        gpu_name = "cpu"

    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    from willow_data import load_willow_folder

    alphaqubit_cls, full_mapper_cls = _load_ntu_classes(args.ntu_dir)

    ckpt_dir = args.ckpt_dir if args.ckpt_dir is not None else ROOT / ".ckpt" / f"e06-ntu-{args.label}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    progress_path = ckpt_dir / "progress.json"
    zs_wrong_path = ckpt_dir / "zero_shot_wrong.npy"

    out_name = f"willow-r10-ntu-{args.label}"
    out_path = args.out if args.out is not None else ROOT / "results" / "e06" / f"{out_name}.json"

    t_start = time.perf_counter()
    split = load_willow_folder(args.folder)
    mapper = build_willow_mapper(full_mapper_cls, split.circuit, args.d, args.rounds)
    print(
        f"WillowMapper: num_z={mapper.mapping_info.num_z} num_x={mapper.mapping_info.num_x} "
        f"num_t={mapper.mapping_info.num_t} det={split.circuit.num_detectors} gpu={gpu_name}",
        flush=True,
    )

    mwpm_te = _decode_matching(split.dem, split.det_test, correlated=False)
    corr_te = _decode_matching(split.dem, split.det_test, correlated=True)
    w_m = np.any(mwpm_te != split.obs_test, axis=1)
    w_c = np.any(corr_te != split.obs_test, axis=1)
    y_te = split.obs_test[:, 0].astype(bool)

    base_model = load_ntu_model(alphaqubit_cls, mapper, args.ckpt, args.device)
    n_params = sum(p.numel() for p in base_model.parameters())

    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        print(
            f"resuming progress from {progress_path} "
            f"(completed={list(progress.get('completed_runs', {}).keys())})",
            flush=True,
        )
    else:
        progress = {
            "experiment": split.name,
            "ckpt": args.ckpt.name,
            "parameters": n_params,
            "gpu_name": gpu_name,
            "baselines": {
                "matching": {"error_rate": float(w_m.mean()), "errors": int(w_m.sum())},
                "correlated_matching": {"error_rate": float(w_c.mean()), "errors": int(w_c.sum())},
            },
            "zero_shot": None,
            "completed_runs": {},
            "elapsed_seconds_prior": 0.0,
        }

    if progress["zero_shot"] is not None and zs_wrong_path.exists():
        zero_shot = progress["zero_shot"]
        w_zs = np.load(zs_wrong_path)
        print(
            f"zero_shot (cached) err={zero_shot['error_rate']:.5f} ({zero_shot['errors']}/{len(w_zs)})",
            flush=True,
        )
    else:
        t0 = time.perf_counter()
        zs_logits = predict_probs(base_model, split.det_test, batch=args.eval_batch, device=args.device)
        w_zs = (zs_logits >= 0) != y_te
        zero_shot = {
            "error_rate": float(w_zs.mean()),
            "errors": int(w_zs.sum()),
            "wilson95": stats.wilson(int(w_zs.sum()), len(w_zs)),
            "eval_seconds": round(time.perf_counter() - t0, 1),
            "vs_matching": stats.mcnemar(w_zs, w_m),
            "vs_correlated_matching": stats.mcnemar(w_zs, w_c),
        }
        np.save(zs_wrong_path, w_zs)
        progress["zero_shot"] = zero_shot
        _write_json_atomic(progress_path, progress)
        print(
            f"zero_shot         err={zero_shot['error_rate']:.5f} ({zero_shot['errors']}/{len(w_zs)}) "
            f"p_vs_m={zero_shot['vs_matching']['p_value']:.3g} p_vs_c={zero_shot['vs_correlated_matching']['p_value']:.3g}",
            flush=True,
        )

    schedule: list[tuple[int, str]] = []
    for seed in args.seeds:
        for kind in ("finetuned", "shuffled_control"):
            if kind == "shuffled_control" and seed != args.seeds[0]:
                continue
            schedule.append((seed, kind))

    runs = []
    for seed, kind in schedule:
        run_key = f"{kind}_seed{seed}"
        if run_key in progress["completed_runs"]:
            r = progress["completed_runs"][run_key]
            runs.append(r)
            print(
                f"{kind:17s} seed={seed} (cached) err={r['error_rate']:.5f} ({r['errors']}/{len(y_te)})",
                flush=True,
            )
            continue

        rng = np.random.default_rng(seed + 77)
        obs_tr = split.obs_train if kind == "finetuned" else split.obs_train[rng.permutation(len(split.obs_train))]
        run_ckpt = ckpt_dir / f"{run_key}.pt"
        model, best_va, ft_seconds = finetune_one(
            base_model,
            split.det_train,
            obs_tr,
            split.det_val,
            split.obs_val,
            epochs=args.epochs,
            batch=args.batch,
            lr=args.lr,
            device=args.device,
            seed=seed,
            ckpt_path=run_ckpt,
            eval_batch=args.eval_batch,
        )
        te_logits = predict_probs(model, split.det_test, batch=args.eval_batch, device=args.device)
        w = (te_logits >= 0) != y_te
        r = {
            "kind": kind,
            "seed": seed,
            "error_rate": float(w.mean()),
            "errors": int(w.sum()),
            "val_error_rate": round(best_va, 5),
            "wilson95": stats.wilson(int(w.sum()), len(w)),
            "ft_seconds": round(ft_seconds, 1),
            "vs_matching": stats.mcnemar(w, w_m),
            "vs_correlated_matching": stats.mcnemar(w, w_c),
            "vs_zero_shot": stats.mcnemar(w, w_zs),
        }
        runs.append(r)
        progress["completed_runs"][run_key] = r
        progress["gpu_name"] = gpu_name
        _write_json_atomic(progress_path, progress)
        if run_ckpt.exists():
            run_ckpt.unlink()
        print(
            f"{kind:17s} seed={seed} err={r['error_rate']:.5f} ({r['errors']}/{len(w)}) "
            f"p_vs_m={r['vs_matching']['p_value']:.3g} p_vs_c={r['vs_correlated_matching']['p_value']:.3g} ({r['ft_seconds']}s)",
            flush=True,
        )

    wall = round(float(progress.get("elapsed_seconds_prior", 0.0)) + (time.perf_counter() - t_start), 1)
    payload = {
        "experiment": split.name,
        "ckpt": args.ckpt.name,
        "parameters": n_params,
        "gpu_name": gpu_name,
        "baselines": {
            "matching": {"error_rate": float(w_m.mean()), "errors": int(w_m.sum())},
            "correlated_matching": {"error_rate": float(w_c.mean()), "errors": int(w_c.sum())},
        },
        "zero_shot": zero_shot,
        "runs": runs,
        "wall_seconds": wall,
    }
    _write_json_atomic(out_path, payload)
    if not args.no_ledger:
        Ledger().add(
            Entry(
                experiment="e06",
                run=out_name,
                model="ntu-alphaqubitv2-d7",
                wall_seconds=wall,
                note=f"device={args.device} gpu={gpu_name} willow_tr={len(split.det_train)}",
            )
        )
    print(f"wrote {out_path} in {wall:.1f}s", flush=True)


if __name__ == "__main__":
    main()
