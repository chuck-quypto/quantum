"""E6 positive controls for the NTU AlphaQubitV2 decoder (review W3, steps 1 and 2).

Stage ``sim``: the checkpoint on its own training distribution (Stim rotated_memory_z,
uniform circuit-level depolarizing noise, rounds = d). A working integration must at
least match plain matching here, which is what the NTU paper reports.

Stage ``willow-sim``: simulated shots from Willow's own noisy circuit, pushed through
(a) the legacy mapper path used in the first E6 run and (b) the layout permutation in
``ntu_layout.py``. If (a) is near chance and (b) is near matching, the mapper was the defect.

Stage ``willow-real``: zero-shot on the real Willow held-out test split via the fixed path.

Results are merged into one JSON file so each stage can run on its own.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pymatching
import stim
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from ntu_layout import choose_layout, reference_circuit, same_type_neighbour_fill
from ntu_model import load_ntu_classes, load_ntu_model, predict_logits

from qwb.referees import stats


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def _matching_wrong(dem: stim.DetectorErrorModel, det: np.ndarray, obs: np.ndarray, *, correlated: bool) -> np.ndarray:
    m = pymatching.Matching.from_detector_error_model(dem, enable_correlations=correlated)
    kw = {"enable_correlations": True} if correlated else {}
    pred = m.decode_batch(det.astype(np.uint8), **kw).astype(bool)
    return np.any(pred != obs.astype(bool), axis=1)


def _row(wrong: np.ndarray, rounds: int, ref: dict[str, np.ndarray] | None = None) -> dict:
    k, n = int(wrong.sum()), len(wrong)
    r = {
        "errors": k,
        "shots": n,
        "error_rate": k / n,
        "wilson95": stats.wilson(k, n),
        "per_round": stats.per_round_error(k / n, rounds) if k / n < 0.5 else None,
    }
    for name, w in (ref or {}).items():
        r[f"vs_{name}"] = stats.mcnemar(wrong, w)
    return r


def _ntu_wrong(model, det, obs, args) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    logits = predict_logits(model, det, batch=args.batch, device=args.device, amp=args.amp)
    return (logits >= 0) != obs[:, 0].astype(bool), time.perf_counter() - t0


def stage_sim(args, A, FM, out: dict) -> None:
    d, rounds = args.d, (args.sim_rounds or args.d)
    model, load = load_ntu_model(A, FM(d, rounds), args.ckpt, args.device)
    out["load_report"] = load
    res = {}
    for p in args.sim_p:
        circ = reference_circuit(d, rounds, p)
        det, obs = circ.compile_detector_sampler(seed=args.seed).sample(args.sim_shots, separate_observables=True)
        dem = circ.detector_error_model(decompose_errors=True)
        w_m = _matching_wrong(dem, det, obs, correlated=False)
        w_c = _matching_wrong(dem, det, obs, correlated=True)
        w_n, secs = _ntu_wrong(model, det, obs, args)
        res[f"p={p}"] = {
            "d": d, "rounds": rounds, "p": p, "seed": args.seed,
            "matching": _row(w_m, rounds),
            "correlated_matching": _row(w_c, rounds),
            "ntu": {**_row(w_n, rounds, {"matching": w_m, "correlated_matching": w_c}), "eval_seconds": round(secs, 1)},
        }
        print(f"sim p={p}: matching {w_m.mean():.5f} corr {w_c.mean():.5f} ntu {w_n.mean():.5f}", flush=True)
    # Pass rule fixed before the run: NTU not significantly worse than plain matching at every p.
    passed = all(
        not (v["ntu"]["errors"] > v["matching"]["errors"] and v["ntu"]["vs_matching"]["p_value"] < 0.05)
        for v in res.values()
    )
    key = "sim" if rounds == d else f"sim_rounds{rounds}"
    out[key] = {"results": res, "pass_rule": "NTU not significantly worse than plain matching (McNemar p<0.05) at every p", "passed": passed}


def stage_willow_sim(args, A, FM, out: dict) -> None:
    from finetune_ntu import legacy_willow_mapper

    circ_path = args.willow_circuit or next(Path(args.folder).glob("circuit_noisy*.stim"))
    circ = stim.Circuit.from_file(circ_path)
    d, rounds = args.d, args.rounds
    det, obs = circ.compile_detector_sampler(seed=args.seed).sample(args.willow_sim_shots, separate_observables=True)
    dem = circ.detector_error_model(decompose_errors=True)
    w_m = _matching_wrong(dem, det, obs, correlated=False)
    w_c = _matching_wrong(dem, det, obs, correlated=True)
    base_ref = {"matching": w_m, "correlated_matching": w_c}

    legacy_mapper = legacy_willow_mapper(FM, circ, d, rounds)
    legacy_model, legacy_load = load_ntu_model(A, legacy_mapper, args.ckpt, args.device)
    w_old, s_old = _ntu_wrong(legacy_model, det, obs, args)
    del legacy_model

    match, layout_report = choose_layout(circ, d, rounds, seed=args.seed + 1)
    fixed_mapper = FM(d, rounds)
    model, _ = load_ntu_model(A, fixed_mapper, args.ckpt, args.device)
    w_new, s_new = _ntu_wrong(model, match.apply(det), obs, args)

    out["willow_sim"] = {
        "circuit": Path(circ_path).name,
        "d": d, "rounds": rounds, "seed": args.seed,
        "matching_own_dem": _row(w_m, rounds),
        "correlated_matching_own_dem": _row(w_c, rounds),
        "ntu_legacy_mapper": {**_row(w_old, rounds, base_ref), "eval_seconds": round(s_old, 1),
                              "same_type_neighbour_fill": same_type_neighbour_fill(legacy_mapper),
                              "num_z": legacy_mapper.mapping_info.num_z, "num_x": legacy_mapper.mapping_info.num_x,
                              "load_report": legacy_load},
        "ntu_fixed_layout": {**_row(w_new, rounds, base_ref), "eval_seconds": round(s_new, 1),
                             "same_type_neighbour_fill": same_type_neighbour_fill(fixed_mapper)},
        "layout_candidates": layout_report,
        "chosen_linear_map": match.linear_map,
    }
    print(f"willow-sim: matching {w_m.mean():.5f} corr {w_c.mean():.5f} legacy {w_old.mean():.5f} fixed {w_new.mean():.5f}", flush=True)


def stage_willow_real(args, A, FM, out: dict) -> None:
    from willow_data import load_willow_folder

    split = load_willow_folder(Path(args.folder))
    match, layout_report = choose_layout(split.circuit, args.d, args.rounds, seed=args.seed + 1)
    model, _ = load_ntu_model(A, FM(args.d, args.rounds), args.ckpt, args.device)
    w_m = _matching_wrong(split.dem, split.det_test, split.obs_test, correlated=False)
    w_c = _matching_wrong(split.dem, split.det_test, split.obs_test, correlated=True)
    w_n, secs = _ntu_wrong(model, match.apply(split.det_test), split.obs_test, args)
    out["willow_real_zero_shot"] = {
        "experiment": split.name,
        "test_shots": len(w_n),
        "matching": _row(w_m, args.rounds),
        "correlated_matching": _row(w_c, args.rounds),
        "ntu_fixed_layout": {**_row(w_n, args.rounds, {"matching": w_m, "correlated_matching": w_c}),
                             "eval_seconds": round(secs, 1)},
        "layout_candidates": layout_report,
    }
    print(f"willow-real zero-shot: matching {w_m.mean():.5f} corr {w_c.mean():.5f} ntu {w_n.mean():.5f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", nargs="+", choices=["sim", "willow-sim", "willow-real"], required=True)
    ap.add_argument("--ckpt", type=Path, default=ROOT / ".data" / "ntu-checkpoints" / "d7.pth")
    ap.add_argument("--ntu-dir", type=Path, default=ROOT / ".data" / "ntu-decoder" / "codes" / "Surface")
    ap.add_argument("--folder", type=Path, default=None, help="Willow d7_at_q6_7/Z/r10 folder")
    ap.add_argument("--willow-circuit", type=Path, default=None)
    ap.add_argument("--d", type=int, default=7)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--sim-p", type=float, nargs="+", default=[0.003, 0.005])
    ap.add_argument("--sim-rounds", type=int, default=None, help="rounds for the sim stage (default d)")
    ap.add_argument("--sim-shots", type=int, default=200_000)
    ap.add_argument("--willow-sim-shots", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--amp", action="store_true", help="bf16 autocast (upstream evaluates in fp32)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "e06" / "ntu-positive-control.json")
    args = ap.parse_args()

    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    A, FM = load_ntu_classes(args.ntu_dir)
    out = json.loads(args.out.read_text()) if args.out.exists() else {}
    out["device"] = torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu"
    t0 = time.perf_counter()
    for st in args.stage:
        {"sim": stage_sim, "willow-sim": stage_willow_sim, "willow-real": stage_willow_real}[st](args, A, FM, out)
        out.setdefault("stage_seconds", {})[st] = round(time.perf_counter() - t0, 1)
        _write(args.out, out)
        t0 = time.perf_counter()
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
