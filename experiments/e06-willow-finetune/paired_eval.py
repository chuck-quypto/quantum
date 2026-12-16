"""E6: paired test and decoder triage for fine-tuned NTU runs on the real Willow d=7 r10 test split.

Inputs are the per-shot test logits that ``finetune_ntu.py --save-dir`` writes
(``<kind>_seed<N>-test-logits.npy``). Every decoder is scored on the same 10,000 held-out
shots (split_seed 2026), with Willow's RL-optimised prior ``.dem``:

- paired exact McNemar of each NTU run against plain matching, correlated matching and Tesseract
  (``det_beam = 15``, beam climbing, no revisits: the settings of ``baselines.py``);
- decoder triage after E5b (``experiments/e05-honest-small-decoder/TRIAGE.md``): a base decoder
  answers every shot, the top fraction of shots ranked by a signal get Tesseract's answer instead.

Signals (lower rank = escalated first):
  random            expectation of a random escalation (exact, no sampling)
  disagree          plain and correlated matching differ, ties by correlated solution weight (free)
  nn_conf           smallest |NTU logit| first
  nn_vs_corr        NTU and correlated matching differ, ordered by |logit|; then the rest by |logit|
  nn_conf+disagree  plain/correlated disagreement first, ordered by |logit|; then the rest by |logit|
  union             NTU, plain or correlated matching do not all agree, ordered by |logit|; then |logit|
  oracle            exactly the shots where the base is wrong and Tesseract right (not available in practice)

Tesseract's per-shot predictions are cached next to ``--out`` so reruns are fast.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pymatching

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from baselines import _run_tess  # noqa: E402
from willow_data import load_willow_folder  # noqa: E402

from qwb.referees import stats  # noqa: E402

FRACTIONS = (0.005, 0.01, 0.02, 0.05)


def _rank_with_priority(first: np.ndarray, key: np.ndarray) -> np.ndarray:
    """Order shots: those with ``first`` true before the rest, each group by ascending ``key``."""
    return np.lexsort((key, ~first))


def triage_table(base_pred, tess_pred, y, signals, fractions, base_name):
    base_w = base_pred != y
    tess_w = tess_pred != y
    n = len(y)
    gap = int(base_w.sum()) - int(tess_w.sum())
    rows = {}
    for f in fractions:
        k = int(round(f * n))
        row = {"escalated": k}
        # exact expectation for random escalation
        diff = (tess_w.astype(int) - base_w.astype(int)).sum()
        row["random"] = {"errors_expected": float(base_w.sum() + diff * k / n)}
        wrong_by = {}
        for name, order in signals.items():
            esc = np.zeros(n, dtype=bool)
            esc[order[:k]] = True
            w = np.where(esc, tess_w, base_w)
            wrong_by[name] = w
            row[name] = {
                "errors": int(w.sum()),
                "gap_closed": None if gap == 0 else round((int(base_w.sum()) - int(w.sum())) / gap, 3),
                "vs_base": stats.mcnemar(w, base_w),
                "vs_tesseract": stats.mcnemar(w, tess_w),
            }
        if "disagree" in wrong_by:
            for name, w in wrong_by.items():
                if name not in ("disagree", "oracle"):
                    row[name]["vs_disagree"] = stats.mcnemar(w, wrong_by["disagree"])
        rows[f"{f:.3f}"] = row
    return {"base": base_name, "base_errors": int(base_w.sum()), "tesseract_errors": int(tess_w.sum()),
            "gap": gap, "fractions": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, required=True, help="Willow d7_at_q6_7/Z/r10")
    ap.add_argument("--logits", type=Path, nargs="+", required=True, help="*-test-logits.npy (or -val-) files")
    ap.add_argument("--split", choices=["test", "val"], default="test",
                    help="val: score the 5,000 validation shots instead (checks triage rules chosen on test)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tess-cache", type=Path, default=None)
    args = ap.parse_args()

    split = load_willow_folder(args.folder)
    det, obs = (split.det_test, split.obs_test) if args.split == "test" else (split.det_val, split.obs_val)
    y = obs[:, 0].astype(bool)
    n = len(y)
    test_hash = hashlib.sha256(np.ascontiguousarray(det).tobytes() + np.ascontiguousarray(obs).tobytes()).hexdigest()[:16]

    m_plain = pymatching.Matching.from_detector_error_model(split.dem)
    m_corr = pymatching.Matching.from_detector_error_model(split.dem, enable_correlations=True)
    p_plain, w_plain_wt = m_plain.decode_batch(det, return_weights=True)
    p_corr, w_corr_wt = m_corr.decode_batch(det, return_weights=True, enable_correlations=True)
    p_plain, p_corr = p_plain[:, 0].astype(bool), p_corr[:, 0].astype(bool)

    cache = args.tess_cache or args.out.with_name(f"tesseract-{args.split}-{test_hash}.npz")
    if cache.exists():
        z = np.load(cache)
        if str(z["test_hash"]) != test_hash:
            raise RuntimeError(f"{cache} is for another test set")
        p_tess, tess_seconds = z["pred"].astype(bool), float(z["seconds"])
    else:
        t0 = time.perf_counter()
        p_tess = _run_tess(split.dem, det, obs.shape[1], workers=args.workers)[:, 0].astype(bool)
        tess_seconds = time.perf_counter() - t0
        np.savez(cache, pred=p_tess, seconds=tess_seconds, test_hash=test_hash)
    print(f"plain={np.mean(p_plain != y):.5f} corr={np.mean(p_corr != y):.5f} "
          f"tesseract={np.mean(p_tess != y):.5f} ({tess_seconds:.0f}s)", flush=True)

    wm, wc, wt = p_plain != y, p_corr != y, p_tess != y
    out = {
        "experiment": split.name, "split": args.split, "test_shots": n, "test_hash": test_hash,
        "baselines": {
            "matching": {"errors": int(wm.sum()), "wilson95": stats.wilson(int(wm.sum()), n)},
            "correlated_matching": {"errors": int(wc.sum()), "wilson95": stats.wilson(int(wc.sum()), n),
                                    "vs_matching": stats.mcnemar(wc, wm)},
            "tesseract": {"errors": int(wt.sum()), "wilson95": stats.wilson(int(wt.sum()), n),
                          "seconds": round(tess_seconds, 1), "workers": args.workers,
                          "vs_correlated_matching": stats.mcnemar(wt, wc)},
        },
        "runs": {},
    }

    disagree = p_plain != p_corr
    sig_free = {"disagree": _rank_with_priority(disagree, -w_corr_wt)}

    all_logits = {}
    for path in args.logits:
        name = re.sub(r"-(test|val)-logits\.npy$", "", path.name)
        if path.parent.name.startswith("save-"):
            name = f"{path.parent.name[5:]}/{name}"
        all_logits[name] = np.load(path).astype(np.float64)
    finetuned = [k for k in all_logits if "finetuned" in k]
    if len(finetuned) > 1:
        all_logits["ensemble_mean_logit(" + ",".join(finetuned) + ")"] = np.mean(
            [all_logits[k] for k in finetuned], axis=0)

    for name, logit in all_logits.items():
        if logit.shape != (n,):
            raise ValueError(f"{name}: logits shape {logit.shape}, expected ({n},)")
        p_nn = logit >= 0
        w = p_nn != y
        conf = np.abs(logit)
        signals = dict(sig_free)
        signals["nn_conf"] = np.argsort(conf, kind="stable")
        signals["nn_vs_corr"] = _rank_with_priority(p_nn != p_corr, conf)
        signals["nn_conf+disagree"] = _rank_with_priority(disagree, conf)
        signals["union"] = _rank_with_priority((p_nn != p_corr) | disagree, conf)
        r = {
            "errors": int(w.sum()), "error_rate": float(w.mean()), "wilson95": stats.wilson(int(w.sum()), n),
            "vs_matching": stats.mcnemar(w, wm),
            "vs_correlated_matching": stats.mcnemar(w, wc),
            "vs_tesseract": stats.mcnemar(w, wt),
            "triage": {},
        }
        for base_name, base_pred in (("correlated_matching", p_corr), ("ntu", p_nn)):
            sig = dict(signals)
            sig["oracle"] = _rank_with_priority((base_pred != y) & (p_tess == y), np.zeros(n))
            r["triage"][base_name] = triage_table(base_pred, p_tess, y, sig, FRACTIONS, base_name)
        out["runs"][name] = r
        t1 = r["triage"]["correlated_matching"]["fractions"]["0.010"]
        print(f"{name}: err={w.mean():.5f} vs corr p={r['vs_correlated_matching']['p_value']:.3g} "
              f"vs tess p={r['vs_tesseract']['p_value']:.3g} | triage@1% corr-base: "
              f"disagree={t1['disagree']['errors']} nn_conf+disagree={t1['nn_conf+disagree']['errors']} "
              f"union={t1['union']['errors']}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
