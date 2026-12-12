"""E5 stronger classical baselines on the exact same held-out shots.

Evaluates plain matching, correlated matching, belief matching (if installed),
and Tesseract (if installed) on identical shots sampled with seed=2000.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from qwb.ledger import Entry, Ledger
from qwb.referees import qec, stats

ROOT = Path(__file__).resolve().parents[2]


def _bm_chunk(args: tuple[str, np.ndarray, int]) -> np.ndarray:
    import stim
    from beliefmatching import BeliefMatching

    circuit_str, det, max_bp_iters = args
    bm = BeliefMatching(stim.Circuit(circuit_str), max_bp_iters=max_bp_iters)
    return bm.decode_batch(det).astype(bool)


def run_belief_matching(circuit, detectors: np.ndarray, *, max_bp_iters: int = 20, workers: int = 1) -> np.ndarray:
    if workers <= 1 or len(detectors) < 2000:
        return _bm_chunk((str(circuit), detectors, max_bp_iters))
    chunks = np.array_split(detectors, workers * 4)
    cstr = str(circuit)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_bm_chunk, [(cstr, c, max_bp_iters) for c in chunks if len(c)]))
    return np.concatenate(parts, axis=0)


def _tess_chunk(args: tuple[str, np.ndarray, int, int]) -> np.ndarray:
    import stim
    from tesseract_decoder import tesseract

    circuit_str, det, det_beam, pqlimit = args
    circuit = stim.Circuit(circuit_str)
    dem = circuit.detector_error_model(decompose_errors=False)
    config = tesseract.TesseractConfig(
        dem=dem,
        pqlimit=pqlimit,
        det_beam=det_beam,
        beam_climbing=True,
        no_revisit_dets=True,
    )
    decoder = config.compile_decoder()
    preds = np.empty((len(det), circuit.num_observables), dtype=bool)
    for i, d in enumerate(det):
        preds[i] = decoder.decode(d)
    return preds


def run_tesseract(circuit, detectors: np.ndarray, *, det_beam: int = 15, pqlimit: int = 200_000, workers: int = 1) -> np.ndarray:
    if workers <= 1 or len(detectors) < 2000:
        return _tess_chunk((str(circuit), detectors, det_beam, pqlimit))
    chunks = np.array_split(detectors, workers * 4)
    cstr = str(circuit)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_tess_chunk, [(cstr, c, det_beam, pqlimit) for c in chunks if len(c)]))
    return np.concatenate(parts, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--distance", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=0)
    ap.add_argument("--p", type=float, default=0.003)
    ap.add_argument("--basis", choices=["z", "x"], default="z")
    ap.add_argument("--test-shots", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=2000)
    ap.add_argument("--decoders", nargs="+", default=["matching", "correlated_matching", "belief_matching", "tesseract"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    rounds = args.rounds or args.distance
    t_start = time.perf_counter()
    circuit = qec.si1000_memory(args.distance, rounds, args.p, basis=args.basis)
    test = qec.sample(circuit, args.test_shots, seed=args.seed)

    wrong: dict[str, np.ndarray] = {}
    timings: dict[str, float] = {}
    skipped: dict[str, str] = {}

    for name in args.decoders:
        t0 = time.perf_counter()
        try:
            if name == "matching":
                pred = qec.matching_predictions(circuit, test.detectors, correlated=False)
            elif name == "correlated_matching":
                pred = qec.matching_predictions(circuit, test.detectors, correlated=True)
            elif name == "belief_matching":
                pred = run_belief_matching(circuit, test.detectors, workers=args.workers)
            elif name == "tesseract":
                pred = run_tesseract(circuit, test.detectors, workers=args.workers)
            else:
                raise ValueError(f"unknown decoder: {name}")
        except ImportError as exc:
            skipped[name] = str(exc)
            print(f"{name:22s} SKIPPED ({exc})", flush=True)
            continue
        dt = time.perf_counter() - t0
        w = np.any(pred != test.observables, axis=1)
        wrong[name] = w
        timings[name] = round(dt, 2)
        err = float(w.mean())
        print(f"{name:22s} err={err:.5f} ({int(w.sum())}/{len(w)}) in {dt:.1f}s", flush=True)

    results = {}
    for name, w in wrong.items():
        err = float(w.mean())
        entry = {
            "error_rate": err,
            "errors": int(w.sum()),
            "shots": len(w),
            "wilson95": stats.wilson(int(w.sum()), len(w)),
            "per_round": stats.per_round_error(err, rounds),
            "decode_seconds": timings[name],
        }
        if "matching" in wrong and name != "matching":
            entry["vs_matching"] = stats.mcnemar(w, wrong["matching"])
        if "correlated_matching" in wrong and name != "correlated_matching":
            entry["vs_correlated_matching"] = stats.mcnemar(w, wrong["correlated_matching"])
        results[name] = entry

    wall = time.perf_counter() - t_start
    out_name = f"d{args.distance}-r{rounds}-p{args.p}-{args.basis}-baselines-{args.test_shots}"
    if args.label:
        out_name += f"-{args.label}"
    out = ROOT / "results" / "e05" / f"{out_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {**vars(args), "rounds": rounds, "noise": "SI1000"},
        "decoders": results,
        "skipped": skipped,
        "wall_seconds": round(wall, 1),
    }
    out.write_text(json.dumps(payload, indent=1))
    Ledger().add(
        Entry(
            experiment="e05",
            run=out_name,
            model=",".join(results.keys()),
            wall_seconds=round(wall, 1),
            note=f"baselines test_shots={args.test_shots}",
        )
    )
    print(f"wrote {out.relative_to(ROOT)} in {wall:.1f}s", flush=True)


if __name__ == "__main__":
    main()
