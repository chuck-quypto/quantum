"""E6 classical baselines on held-out real Google Willow surface-code splits.

Evaluates plain matching, correlated matching, belief matching (if installed),
and Tesseract (if installed) on identical held-out Willow test shots using the
experiment's detector error model (.dem).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pymatching
import stim
from willow_data import load_willow_folder

from qwb.ledger import Entry, Ledger
from qwb.referees import stats

ROOT = Path(__file__).resolve().parents[2]


def _matching_from_dem(dem: stim.DetectorErrorModel, det: np.ndarray, *, correlated: bool) -> np.ndarray:
    m = pymatching.Matching.from_detector_error_model(dem, enable_correlations=correlated)
    kw = {"enable_correlations": True} if correlated else {}
    return m.decode_batch(det, **kw).astype(bool)


def _bm_chunk(args: tuple[str, np.ndarray, int]) -> np.ndarray:
    from beliefmatching import BeliefMatching

    dem_str, det, max_bp_iters = args
    bm = BeliefMatching(stim.DetectorErrorModel(dem_str), max_bp_iters=max_bp_iters)
    return bm.decode_batch(det).astype(bool)


def _run_bm(dem: stim.DetectorErrorModel, det: np.ndarray, *, workers: int, max_bp_iters: int = 20) -> np.ndarray:
    if workers <= 1 or len(det) < 1000:
        return _bm_chunk((str(dem), det, max_bp_iters))
    chunks = np.array_split(det, workers * 4)
    dstr = str(dem)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_bm_chunk, [(dstr, c, max_bp_iters) for c in chunks if len(c)]))
    return np.concatenate(parts, axis=0)


def _tess_chunk(args: tuple[str, np.ndarray, int, int, int]) -> np.ndarray:
    from tesseract_decoder import tesseract

    dem_str, det, n_obs, det_beam, pqlimit = args
    dem = stim.DetectorErrorModel(dem_str)
    config = tesseract.TesseractConfig(
        dem=dem,
        pqlimit=pqlimit,
        det_beam=det_beam,
        beam_climbing=True,
        no_revisit_dets=True,
    )
    decoder = config.compile_decoder()
    preds = np.empty((len(det), n_obs), dtype=bool)
    for i, d in enumerate(det):
        preds[i] = decoder.decode(d)
    return preds


def _run_tess(
    dem: stim.DetectorErrorModel,
    det: np.ndarray,
    n_obs: int,
    *,
    workers: int,
    det_beam: int = 15,
    pqlimit: int = 200_000,
) -> np.ndarray:
    if workers <= 1 or len(det) < 1000:
        return _tess_chunk((str(dem), det, n_obs, det_beam, pqlimit))
    chunks = np.array_split(det, workers * 4)
    dstr = str(dem)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_tess_chunk, [(dstr, c, n_obs, det_beam, pqlimit) for c in chunks if len(c)]))
    return np.concatenate(parts, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, required=True, help="Extracted Willow experiment folder")
    ap.add_argument("--decoders", nargs="+", default=["matching", "correlated_matching", "belief_matching", "tesseract"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    t_start = time.perf_counter()
    split = load_willow_folder(args.folder)
    det_te, obs_te = split.det_test, split.obs_test
    n_obs = obs_te.shape[1]

    wrong: dict[str, np.ndarray] = {}
    timings: dict[str, float] = {}
    skipped: dict[str, str] = {}

    for name in args.decoders:
        t0 = time.perf_counter()
        try:
            if name == "matching":
                pred = _matching_from_dem(split.dem, det_te, correlated=False)
            elif name == "correlated_matching":
                pred = _matching_from_dem(split.dem, det_te, correlated=True)
            elif name == "belief_matching":
                pred = _run_bm(split.dem, det_te, workers=args.workers)
            elif name == "tesseract":
                pred = _run_tess(split.dem, det_te, n_obs, workers=args.workers)
            else:
                raise ValueError(f"unknown decoder: {name}")
        except ImportError as exc:
            skipped[name] = str(exc)
            print(f"{name:22s} SKIPPED ({exc})", flush=True)
            continue
        dt = time.perf_counter() - t0
        w = np.any(pred != obs_te, axis=1)
        wrong[name] = w
        timings[name] = round(dt, 2)
        print(f"{name:22s} err={float(w.mean()):.5f} ({int(w.sum())}/{len(w)}) in {dt:.1f}s", flush=True)

    results = {}
    for name, w in wrong.items():
        err = float(w.mean())
        entry = {
            "error_rate": err,
            "errors": int(w.sum()),
            "shots": len(w),
            "wilson95": stats.wilson(int(w.sum()), len(w)),
            "decode_seconds": timings[name],
        }
        if "matching" in wrong and name != "matching":
            entry["vs_matching"] = stats.mcnemar(w, wrong["matching"])
        if "correlated_matching" in wrong and name != "correlated_matching":
            entry["vs_correlated_matching"] = stats.mcnemar(w, wrong["correlated_matching"])
        results[name] = entry

    wall = time.perf_counter() - t_start
    out_name = f"willow-{split.name}-baselines" + (f"-{args.label}" if args.label else "")
    out = ROOT / "results" / "e06" / f"{out_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": split.name,
        "train_shots": len(split.det_train),
        "val_shots": len(split.det_val),
        "test_shots": len(split.det_test),
        "decoders": results,
        "skipped": skipped,
        "wall_seconds": round(wall, 1),
    }
    out.write_text(json.dumps(payload, indent=1))
    Ledger().add(
        Entry(
            experiment="e06",
            run=out_name,
            model=",".join(results.keys()),
            wall_seconds=round(wall, 1),
            note=f"willow baselines test_shots={len(det_te)}",
        )
    )
    print(f"wrote {out.relative_to(ROOT)} in {wall:.1f}s", flush=True)


if __name__ == "__main__":
    main()
