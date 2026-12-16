"""E5c: is the learned triage signal cheap enough? Time each part of the d7 triage recipe on one machine.

Times, on the 2M seed-2000 test shots: plain and correlated matching (both needed for `disagree`), the network's
forward pass on the GPU (batch 8192, after a warm-up), and Tesseract on one worker for a sample of shots chosen
by random / `disagree` top 1% / `learned+disagree` top 1%. Reports the cost of each recipe as a share of running
Tesseract on every shot (estimated from the random sample).

Usage: python timing.py results/e05/models/<d7 plain-base model>.pt --sample 2000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from train import ResidualDecoder, Volumes, logits  # noqa: E402
from triage import _tess_chunk, matching_with_weights, order_from  # noqa: E402

from qwb.referees import qec  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--test-shots", type=int, default=2_000_000)
    ap.add_argument("--sample", type=int, default=2000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    ck = torch.load(args.model, weights_only=False, map_location="cpu")
    circuit = qec.si1000_memory(ck["distance"], ck["rounds"], ck["p"], basis=ck["basis"])
    dem = circuit.detector_error_model(decompose_errors=True)
    tdem = str(circuit.detector_error_model(decompose_errors=False))
    idx, grid = qec.detector_grid(circuit)
    test = qec.sample(circuit, args.test_shots, seed=2000)
    n = len(test.observables)
    out = {"model": args.model, "shots": n, "device": args.device,
           "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None}
    t0 = time.perf_counter(); plain, _ = matching_with_weights(dem, test.detectors, correlated=False); out["plain_matching_s"] = time.perf_counter() - t0
    t0 = time.perf_counter(); corr, corr_w = matching_with_weights(dem, test.detectors, correlated=True); out["corr_matching_s"] = time.perf_counter() - t0
    base = corr if ck["base"] == "correlated" else plain
    model = ResidualDecoder(tuple(ck["grid"]), ck["n_obs"], ck["width"]); model.load_state_dict(ck["model"]); model.to(args.device)
    vol = Volumes(idx, grid, args.device, packed_detectors=circuit.num_detectors)
    packed = torch.from_numpy(np.packbits(test.detectors, axis=1, bitorder="little"))
    m = torch.from_numpy(base.astype(np.float32))
    logits(model, vol, packed[:50_000], m[:50_000], batch=8192, device=args.device)  # warm-up
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    lg = logits(model, vol, packed, m, batch=8192, device=args.device).max(axis=1).astype(np.float64)
    out["network_s"] = time.perf_counter() - t0
    rng = np.random.default_rng(7)
    disagree = np.any(plain != corr, axis=1).astype(np.float64)
    k = int(round(0.01 * n))
    pools = {"random": rng.permutation(n), "disagree@1%": order_from(disagree, corr_w, rng=rng)[:k],
             "learned+disagree@1%": order_from(disagree, lg, rng=rng)[:k]}
    srng = np.random.default_rng(11)
    out["tesseract_ms_per_shot_one_worker"] = {}
    for name, pool in pools.items():
        sel = srng.choice(pool, size=min(args.sample, len(pool)), replace=False)
        t0 = time.perf_counter()
        _tess_chunk((tdem, test.detectors[sel], ck["n_obs"], 15, 200_000))
        out["tesseract_ms_per_shot_one_worker"][name] = 1e3 * (time.perf_counter() - t0) / len(sel)
        print(name, f"{out['tesseract_ms_per_shot_one_worker'][name]:.1f} ms/shot", flush=True)
    t = out["tesseract_ms_per_shot_one_worker"]
    full = t["random"] * n / 1e3  # one-worker seconds for Tesseract on every shot
    fast = out["plain_matching_s"] + out["corr_matching_s"]
    out["cost_share_of_full_tesseract"] = {
        "disagree@1%": (fast + t["disagree@1%"] * k / 1e3) / full,
        "learned+disagree@1%": (fast + out["network_s"] + t["learned+disagree@1%"] * k / 1e3) / full,
        "note": "single-thread CPU seconds for matching and Tesseract, GPU wall seconds for the network",
    }
    print(json.dumps(out, indent=1))
    dest = ROOT / "results" / "e05" / f"timing-{Path(args.model).stem}.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"wrote {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
