"""Does belief matching tie correlated matching at distance 7 because 20 BP iterations are too few?

Decodes the first --shots of the standard held-out set (seed 2000, 2,000,000 shots sampled, so the shots are the
same as every other E5 result) with belief matching at several iteration counts, paired against correlated matching.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from baselines import run_belief_matching
from qwb.referees import qec, stats

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--distance", type=int, default=7)
    ap.add_argument("--p", type=float, default=0.003)
    ap.add_argument("--shots", type=int, default=500_000)
    ap.add_argument("--iters", type=int, nargs="+", default=[20, 60, 200])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ap.parse_args()

    circuit = qec.si1000_memory(args.distance, args.distance, args.p)
    test = qec.sample(circuit, 2_000_000, seed=2000)
    det, obs = test.detectors[:args.shots], test.observables[:args.shots]
    del test
    corr = np.any(qec.matching_predictions(circuit, det, correlated=True) != obs, axis=1)
    out = {"config": vars(args), "correlated_matching": {"errors": int(corr.sum()), "shots": len(corr)}, "belief_matching": {}}
    print(f"correlated_matching errors={int(corr.sum())}/{len(corr)}", flush=True)
    for it in args.iters:
        t0 = time.perf_counter()
        bm = np.any(run_belief_matching(circuit, det, max_bp_iters=it, workers=args.workers) != obs, axis=1)
        dt = time.perf_counter() - t0
        out["belief_matching"][str(it)] = {"errors": int(bm.sum()), "seconds": round(dt, 1),
                                           "vs_correlated_matching": stats.mcnemar(bm, corr)}
        m = out["belief_matching"][str(it)]["vs_correlated_matching"]
        print(f"bp_iters={it:4d} errors={int(bm.sum())} vs corr only_bm={m['only_a_wrong']} only_corr={m['only_b_wrong']} "
              f"p={m['p_value']:.3g} ({dt:.0f}s)", flush=True)
    path = ROOT / "results" / "e05" / f"d{args.distance}-bm-iters-{args.shots}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
