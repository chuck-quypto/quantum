"""Re-score a saved E5 model with a finer flip-threshold grid, without retraining.

train.py picks the flip threshold from nine validation quantiles, the strictest being 0.9999 (flip the top
0.01% of shots). At distance 7 both models flip about 0.01% of shots, the edge of that grid, so a better
threshold may lie beyond it. This script rebuilds the exact validation shots (the last 5% of the training seed,
sampled in the same chunks as qec.sample_packed), picks the threshold on them from a much finer grid, and
scores the same 2M seed-2000 test shots. It also reports the original grid's choice as a check that the
saved model reproduces train.py's number.

Usage:
  python rescore.py results/e05/models/d7-r7-p0.003-z-60000000-packed-w5-e4-b4096-lr0.002-w32-model-s0.pt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pymatching
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import ResidualDecoder, Volumes, logits, provenance  # noqa: E402

from qwb.referees import qec, stats  # noqa: E402

ORIGINAL_QUANTILES = [0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995, 0.9999]
FINE_QUANTILES = sorted(set(ORIGINAL_QUANTILES) | {1 - 10 ** e for e in np.linspace(-1, -6, 51)})


def validation_shots(circuit, train_shots: int, correlated: bool, chunk: int = 5_000_000):
    """The last max(1000, n // 20) shots of the packed training sample, bit-identical to train.py --packed."""
    n_val = max(1000, train_shots // 20)
    first = train_shots - n_val
    sampler = circuit.compile_detector_sampler(seed=1000)
    dem = circuit.detector_error_model(decompose_errors=True)
    m = pymatching.Matching.from_detector_error_model(dem, enable_correlations=correlated)
    n_obs = circuit.num_observables
    dets, preds, obs = [], [], []
    for start in range(0, train_shots, chunk):
        k = min(chunk, train_shots - start)
        d, o = sampler.sample(k, separate_observables=True, bit_packed=True)
        if start + k <= first:
            continue
        lo = max(0, first - start)
        d, o = d[lo:], o[lo:]
        kw = {"enable_correlations": True} if correlated else {}
        dets.append(d)
        preds.append(m.decode_batch(d, bit_packed_shots=True, **kw).astype(np.uint8))
        obs.append(np.unpackbits(o, axis=1, count=n_obs, bitorder="little"))
    return np.concatenate(dets), np.concatenate(preds), np.concatenate(obs)


def pick(val_logits, val_target, quantiles):
    best_t, best_err = 1e9, float(val_target.any(axis=1).mean())
    for t in np.quantile(val_logits, quantiles):
        err = float(((val_logits > t) != (val_target > 0.5)).any(axis=1).mean())
        if err < best_err:
            best_t, best_err = float(t), err
    return best_t, best_err


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--test-shots", type=int, default=2_000_000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    t0 = time.perf_counter()
    ck = torch.load(args.model, weights_only=False, map_location="cpu")
    if not ck.get("packed"):
        raise SystemExit("only --packed models are supported")
    circuit = qec.si1000_memory(ck["distance"], ck["rounds"], ck["p"], basis=ck["basis"])
    idx, grid = qec.detector_grid(circuit)
    correlated = ck["base"] == "correlated"
    model = ResidualDecoder(tuple(grid), ck["n_obs"], ck["width"])
    model.load_state_dict(ck["model"])
    model.to(args.device)
    vol = Volumes(idx, grid, args.device, packed_detectors=circuit.num_detectors)

    vd, vp, vo = validation_shots(circuit, ck["train_shots"], correlated)
    vy = vp ^ vo
    vl = logits(model, vol, torch.from_numpy(vd), torch.from_numpy(vp.astype(np.float32)), batch=args.batch, device=args.device)
    print(f"validation shots: {len(vd)} (matching wrong on {vy.any(axis=1).mean():.5f})", flush=True)

    test = qec.sample(circuit, args.test_shots, seed=2000)
    base_te = qec.matching_predictions(circuit, test.detectors, correlated=correlated)
    mwpm = qec.matching_predictions(circuit, test.detectors)
    corr = qec.matching_predictions(circuit, test.detectors, correlated=True)
    wrong_m = np.any(mwpm != test.observables, axis=1)
    wrong_c = np.any(corr != test.observables, axis=1)
    packed_te = np.packbits(test.detectors, axis=1, bitorder="little")
    tl = logits(model, vol, torch.from_numpy(packed_te), torch.from_numpy(base_te.astype(np.float32)), batch=args.batch,
                device=args.device)

    out = {"model": args.model, "train_shots": ck["train_shots"], "validation_shots": int(len(vd)),
           "provenance": provenance(test.detectors), "baselines": {
               "matching": float(wrong_m.mean()), "correlated_matching": float(wrong_c.mean())}}
    for label, qs in (("original_grid", ORIGINAL_QUANTILES), ("fine_grid", FINE_QUANTILES)):
        thr, val_err = pick(vl, vy, qs)
        flip = tl > thr
        w = np.any((base_te ^ flip) != test.observables, axis=1)
        out[label] = {"threshold": thr, "validation_error": val_err, "error_rate": float(w.mean()),
                      "wilson95": stats.wilson(int(w.sum()), len(w)), "flip_fraction": float(flip.mean()),
                      "vs_matching": stats.mcnemar(w, wrong_m), "vs_correlated_matching": stats.mcnemar(w, wrong_c)}
        r = out[label]
        print(f"{label:14s} thr={thr:.3f} flips={r['flip_fraction']:.5f} err={r['error_rate']:.6f} "
              f"p_vs_matching={r['vs_matching']['p_value']:.3g} p_vs_corr={r['vs_correlated_matching']['p_value']:.3g}",
              flush=True)
    # the whole validation curve, so the choice can be inspected
    out["validation_curve"] = [{"quantile": float(q), "threshold": float(t),
                                "validation_error": float(((vl > t) != (vy > 0.5)).any(axis=1).mean())}
                               for q, t in zip(FINE_QUANTILES, np.quantile(vl, FINE_QUANTILES))]
    out["wall_seconds"] = round(time.perf_counter() - t0, 1)
    dest = ROOT / "results" / "e05" / f"rescore-{Path(args.model).stem}.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"wrote {dest.relative_to(ROOT)} in {out['wall_seconds']:.0f}s")


if __name__ == "__main__":
    main()
