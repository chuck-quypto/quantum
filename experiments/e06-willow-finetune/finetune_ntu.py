"""E6 Part 2: zero-shot vs. fine-tuned NTU AlphaQubitV2 (d7.pth) on real Google Willow d=7 data.

Revised 2026-12-15 after the code review (C3, M8):
- Willow detectors are permuted into the Stim reference layout the checkpoint was trained on
  (``ntu_layout.py``) and the upstream ``FullMapper`` is used unchanged. The first run passed
  Willow coordinates to the mapper, which mislabelled stabilizer types (see ntu_layout.py).
- Checkpoint loading raises unless every learnable tensor loads (``ntu_model.load_ntu_model``).
- Zero-shot uses the model's own decision rule (logit >= 0); nothing is tuned on Willow labels.
- Fine-tuning can pool training shots from other Willow d=7 Z round counts (``--extra-folders``).
  Each round count keeps its own layout; validation and test stay on the r10 split.
- Epoch 0 (the pretrained model) is a candidate for best-on-validation, so fine-tuning cannot
  report a model that is worse on validation than zero-shot.
- Cached progress is keyed by a hash of the configuration; wall time accumulates across resumes.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from ntu_model import (
    final_logits,
    layout_tensors,
    load_ntu_classes,
    load_ntu_model,
    predict_logits,
    use_layout,
)

from qwb.ledger import Entry, Ledger
from qwb.referees import stats

# Kept for the old tests and callers.
predict_probs = predict_logits
_load_ntu_classes = load_ntu_classes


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


class _Coord3Proxy:
    def __init__(self, circuit):
        self._c = circuit

    def get_detector_coordinates(self):
        return {k: [v[0] * 2.0, v[1] * 2.0, v[2]] for k, v in self._c.get_detector_coordinates().items()}


def legacy_willow_mapper(full_mapper_cls: Any, circuit: Any, d: int, rounds: int) -> Any:
    """The mapper the first E6 run used (Willow coordinates x2 fed to FullMapper). Diagnostic only."""

    class WillowMapper(full_mapper_cls):
        def __init__(self, _circuit, _d: int, _rounds: int):
            nn.Module.__init__(self)
            self.d = _d
            self.rounds = _rounds
            self.circuit = _Coord3Proxy(_circuit)
            self.mapping_info = self._build_full_mapping()
            for k in ("gather_z", "valid_z", "z_neighbors", "z_hint_neighbors",
                      "gather_x", "valid_x", "x_neighbors", "x_hint_neighbors"):
                self.register_buffer(k, getattr(self.mapping_info, k))

    return WillowMapper(circuit, d, rounds)


build_willow_mapper = legacy_willow_mapper


def _decode_matching(dem, det: np.ndarray, *, correlated: bool) -> np.ndarray:
    m = pymatching.Matching.from_detector_error_model(dem, enable_correlations=correlated)
    kw = {"enable_correlations": True} if correlated else {}
    return m.decode_batch(det, **kw).astype(bool)


def finetune_one(
    base_model: nn.Module,
    det_tr: np.ndarray | list[tuple[dict | None, np.ndarray, np.ndarray]],
    obs_tr: np.ndarray | None,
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
    eval_layout: dict | None = None,
    include_epoch0: bool = False,
    amp: bool = True,
    micro_batch: int = 0,
) -> tuple[nn.Module, float, float, list[dict[str, float]]]:
    """Fine-tune a copy of ``base_model``; return the best-on-validation model and the curve.

    ``det_tr`` is either one array (with ``obs_tr``) or a list of ``(layout, det, obs)`` groups,
    where ``layout`` comes from ``ntu_model.layout_tensors`` (None keeps the model's own).
    Batches never mix groups. Validation runs with ``eval_layout``.
    """
    groups = [(None, det_tr, obs_tr)] if isinstance(det_tr, np.ndarray) else list(det_tr)
    torch.manual_seed(seed)
    model = copy.deepcopy(base_model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n_batches = sum((len(g[1]) + batch - 1) // batch for g in groups)
    steps = max(1, epochs * n_batches)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    loss_fn = nn.BCEWithLogitsLoss()
    use_amp = amp and device.startswith("cuda")
    gen = torch.Generator().manual_seed(seed)
    y_va = obs_va[:, 0].astype(bool)

    def _val_err() -> float:
        if eval_layout is not None:
            use_layout(model, eval_layout)
        return float(((predict_logits(model, det_va, batch=eval_batch, device=device) >= 0) != y_va).mean())

    start_ep = 0
    best_va_err = _val_err() if include_epoch0 else 1.0
    best_state = copy.deepcopy(model.state_dict())
    prior_seconds = 0.0
    history: list[dict[str, float]] = [{"epoch": 0, "val_err": best_va_err}] if include_epoch0 else []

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
        history = list(ckpt.get("history", history))
        print(f"  resumed {ckpt_path.name} at ep {start_ep}/{epochs} (best_va={best_va_err:.5f})", flush=True)

    t_loop_start = time.perf_counter()
    for ep in range(start_ep, epochs):
        model.train()
        plan = []
        for gi, (_, det, _) in enumerate(groups):
            perm = torch.randperm(len(det), generator=gen).numpy()
            plan += [(gi, perm[i : i + batch]) for i in range(0, len(perm), batch)]
        order = torch.randperm(len(plan), generator=gen).numpy() if len(groups) > 1 else range(len(plan))
        loss_sum, loss_n = 0.0, 0
        for k in order:
            gi, j = plan[k]
            layout, det, obs = groups[gi]
            if layout is not None:
                use_layout(model, layout)
            opt.zero_grad(set_to_none=True)
            mb = micro_batch or len(j)
            for i0 in range(0, len(j), mb):
                jj = j[i0 : i0 + mb]
                x = torch.from_numpy(det[jj].astype(np.float32)).to(device)
                y = torch.from_numpy(obs[jj, 0].astype(np.float32)).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    loss = loss_fn(final_logits(model(x)).float(), y)
                (loss * (len(jj) / len(j))).backward()
                loss_sum += float(loss.detach()) * len(jj)
                loss_n += len(jj)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        va_err = _val_err()
        if va_err < best_va_err:
            best_va_err = va_err
            best_state = copy.deepcopy(model.state_dict())
        run_seconds = prior_seconds + (time.perf_counter() - t_loop_start)
        history.append({"epoch": ep + 1, "val_err": va_err, "train_loss": loss_sum / max(1, loss_n),
                        "seconds": round(run_seconds, 1)})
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
                    "history": history,
                },
            )
        print(f"  ep {ep + 1}/{epochs} val_err={va_err:.5f} (best={best_va_err:.5f}, {run_seconds:.0f}s)", flush=True)

    total_seconds = prior_seconds + (time.perf_counter() - t_loop_start)
    model.load_state_dict(best_state)
    if eval_layout is not None:
        use_layout(model, eval_layout)
    return model, best_va_err, total_seconds, history


def _config_hash(args: argparse.Namespace) -> str:
    keys = ("folder", "extra_folders", "epochs", "batch", "lr", "seeds", "d", "rounds", "ckpt", "controls",
            "limit_train", "dem_shots", "dem_seed")
    cfg = {k: str(getattr(args, k)) for k in keys}
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def main() -> None:
    from ntu_layout import choose_layout
    from willow_data import load_willow_folder

    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, required=True, help="Willow d7_at_q6_7/Z/r10 (train/val/test split)")
    ap.add_argument("--extra-folders", type=Path, nargs="*", default=[],
                    help="other Willow d7 Z round-count folders; all their shots are added to training")
    ap.add_argument("--ckpt", type=Path, default=ROOT / ".data" / "ntu-checkpoints" / "d7.pth")
    ap.add_argument("--ntu-dir", type=Path, default=ROOT / ".data" / "ntu-decoder" / "codes" / "Surface")
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--d", type=int, default=7)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--eval-batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--controls", choices=["first", "none"], default="first")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--label", default="d7-z-r10-fixed")
    ap.add_argument("--no-ledger", action="store_true")
    ap.add_argument("--dem-shots", type=int, default=0,
                    help="add N synthetic training shots sampled from the r10 folder's error model (the RL-optimised "
                         "prior correlated matching uses); validation and test stay real")
    ap.add_argument("--dem-seed", type=int, default=12345)
    ap.add_argument("--micro-batch", type=int, default=0,
                    help="split each batch into chunks of this size and accumulate gradients (fits 8 GB cards)")
    ap.add_argument("--limit-train", type=int, default=0, help="smoke test: keep only N shots per training group")
    ap.add_argument("--save-dir", type=Path, default=None,
                    help="keep each run's best weights and its test/val logits here (for paired_eval.py)")
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.label):
        raise ValueError(f"Invalid --label {args.label!r}")

    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(0)
    else:
        gpu_name = "cpu"

    A, FM = load_ntu_classes(args.ntu_dir)
    cfg = _config_hash(args)
    ckpt_dir = args.ckpt_dir if args.ckpt_dir is not None else ROOT / ".ckpt" / f"e06-ntu-{args.label}-{cfg}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    progress_path = ckpt_dir / "progress.json"
    out_name = f"willow-r10-ntu-{args.label}"
    out_path = args.out if args.out is not None else ROOT / "results" / "e06" / f"{out_name}.json"

    t_start = time.perf_counter()
    split = load_willow_folder(args.folder)
    match, layout_report = choose_layout(split.circuit, args.d, args.rounds)
    mapper = FM(args.d, args.rounds)
    det_tr, det_va, det_te = (match.apply(x) for x in (split.det_train, split.det_val, split.det_test))

    torch.manual_seed(0)
    base_model, load_report = load_ntu_model(A, mapper, args.ckpt, args.device)
    eval_layout = layout_tensors(base_model, mapper)

    groups: list[tuple[dict | None, np.ndarray, np.ndarray]] = [(eval_layout, det_tr, split.obs_train)]
    extra_info = []
    for folder in args.extra_folders:
        ex = load_willow_folder(folder, train_frac=1.0, val_frac=0.0)
        r = int(re.search(r"r(\d+)", Path(folder).name).group(1))
        ex_match, _ = choose_layout(ex.circuit, args.d, r)
        groups.append((layout_tensors(base_model, FM(args.d, r)), ex_match.apply(ex.det_train), ex.obs_train))
        extra_info.append({"folder": Path(folder).name, "rounds": r, "shots": len(ex.det_train)})
        print(f"extra training data {folder}: rounds={r} shots={len(ex.det_train)}", flush=True)
    if args.dem_shots:
        if split.dem.num_detectors != split.circuit.num_detectors:
            raise ValueError("error model and circuit disagree on the detector count")
        sampler = split.dem.compile_sampler(seed=args.dem_seed)
        syn_det, syn_obs, _ = sampler.sample(args.dem_shots)
        groups.append((eval_layout, match.apply(syn_det.astype(bool)), syn_obs.astype(bool)))
        extra_info.append({"folder": "synthetic-from-r10-dem", "rounds": args.rounds, "shots": args.dem_shots,
                           "seed": args.dem_seed, "error_rate_obs0": float(syn_obs[:, 0].mean())})
        print(f"synthetic training data from the r10 error model: {args.dem_shots} shots", flush=True)
    if args.limit_train:
        groups = [(lay, det[: args.limit_train], obs[: args.limit_train]) for lay, det, obs in groups]
    n_train = sum(len(g[1]) for g in groups)

    w_m = np.any(_decode_matching(split.dem, split.det_test, correlated=False) != split.obs_test, axis=1)
    w_c = np.any(_decode_matching(split.dem, split.det_test, correlated=True) != split.obs_test, axis=1)
    y_te = split.obs_test[:, 0].astype(bool)

    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {
        "config_hash": cfg, "zero_shot": None, "completed_runs": {}, "elapsed_seconds_prior": 0.0}
    if progress.get("config_hash") != cfg:
        raise RuntimeError(f"{progress_path} belongs to another configuration")
    elapsed_prior = float(progress.get("elapsed_seconds_prior", 0.0))

    def _save_progress() -> None:
        progress["elapsed_seconds_prior"] = elapsed_prior + (time.perf_counter() - t_start)
        _write_json_atomic(progress_path, progress)

    save_dir = args.save_dir
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    zs_wrong_path = ckpt_dir / "zero_shot_wrong.npy"
    if progress["zero_shot"] is not None and zs_wrong_path.exists():
        zero_shot, w_zs = progress["zero_shot"], np.load(zs_wrong_path)
    else:
        t0 = time.perf_counter()
        zs_logits = predict_logits(base_model, det_te, batch=args.eval_batch, device=args.device)
        w_zs = (zs_logits >= 0) != y_te
        if save_dir is not None:
            np.save(save_dir / "zero_shot-test-logits.npy", np.asarray(zs_logits, dtype=np.float32))
        zero_shot = {
            "error_rate": float(w_zs.mean()), "errors": int(w_zs.sum()),
            "wilson95": stats.wilson(int(w_zs.sum()), len(w_zs)),
            "eval_seconds": round(time.perf_counter() - t0, 1),
            "vs_matching": stats.mcnemar(w_zs, w_m),
            "vs_correlated_matching": stats.mcnemar(w_zs, w_c),
        }
        np.save(zs_wrong_path, w_zs)
        progress["zero_shot"] = zero_shot
        _save_progress()
    print(f"zero_shot err={zero_shot['error_rate']:.5f} matching={w_m.mean():.5f} corr={w_c.mean():.5f}", flush=True)

    schedule = [(s, "finetuned") for s in args.seeds]
    if args.controls == "first":
        schedule.insert(1, (args.seeds[0], "shuffled_control"))

    runs = []
    for seed, kind in schedule:
        key = f"{kind}_seed{seed}"
        if key in progress["completed_runs"]:
            runs.append(progress["completed_runs"][key])
            continue
        rng = np.random.default_rng(seed + 77)
        tr_groups = groups if kind == "finetuned" else [
            (lay, det, obs[rng.permutation(len(obs))]) for lay, det, obs in groups]
        run_ckpt = ckpt_dir / f"{key}.pt"
        model, best_va, ft_seconds, history = finetune_one(
            base_model, tr_groups, None, det_va, split.obs_val,
            epochs=args.epochs, batch=args.batch, lr=args.lr, device=args.device, seed=seed,
            ckpt_path=run_ckpt, eval_batch=args.eval_batch, eval_layout=eval_layout, include_epoch0=True,
            micro_batch=args.micro_batch,
        )
        te_logits = predict_logits(model, det_te, batch=args.eval_batch, device=args.device)
        w = (te_logits >= 0) != y_te
        if save_dir is not None:
            np.save(save_dir / f"{key}-test-logits.npy", np.asarray(te_logits, dtype=np.float32))
            va_logits = predict_logits(model, det_va, batch=args.eval_batch, device=args.device)
            np.save(save_dir / f"{key}-val-logits.npy", np.asarray(va_logits, dtype=np.float32))
            _save_torch_atomic(save_dir / f"{key}-best.pt",
                               {"model_state": model.state_dict(), "val_err": best_va, "config_hash": cfg,
                                "label": args.label, "seed": seed, "kind": kind})
        r = {
            "kind": kind, "seed": seed, "error_rate": float(w.mean()), "errors": int(w.sum()),
            "val_error_rate": round(best_va, 5), "wilson95": stats.wilson(int(w.sum()), len(w)),
            "ft_seconds": round(ft_seconds, 1),
            "vs_matching": stats.mcnemar(w, w_m),
            "vs_correlated_matching": stats.mcnemar(w, w_c),
            "vs_zero_shot": stats.mcnemar(w, w_zs),
            "history": history,
        }
        runs.append(r)
        progress["completed_runs"][key] = r
        _save_progress()
        if run_ckpt.exists():
            run_ckpt.unlink()
        print(f"{kind:17s} seed={seed} err={r['error_rate']:.5f} ({r['ft_seconds']}s)", flush=True)
        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    wall = round(elapsed_prior + (time.perf_counter() - t_start), 1)
    payload = {
        "experiment": split.name,
        "config_hash": cfg,
        "load_report": load_report,
        "layout": {"chosen_linear_map": match.linear_map, "candidates": layout_report},
        "gpu_name": gpu_name,
        "train_shots": n_train,
        "extra_training_folders": extra_info,
        "hyperparameters": {"epochs": args.epochs, "batch": args.batch, "lr": args.lr},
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
        Ledger().add(Entry(experiment="e06", run=out_name, model="ntu-alphaqubitv2-d7", wall_seconds=wall,
                           note=f"device={args.device} gpu={gpu_name} train={n_train}"))
    print(f"wrote {out_path} in {wall:.1f}s", flush=True)


if __name__ == "__main__":
    main()
