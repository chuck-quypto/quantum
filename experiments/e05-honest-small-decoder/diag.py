"""E5c: why does a residual model on correlated matching never flip? Diagnose saved E5 models.

The E5 decoder flips the base matcher's answer when the network's score passes a threshold picked on
validation shots. A flip only lowers the error count if more than half of the flipped shots really were
base errors, so "never flip" can mean two different things:
  (a) the network learned nothing (its scores carry no information about base errors), or
  (b) it ranks shots usefully, but even its most confident shots are base errors less than half the time.
This script separates them. For each saved model it reports, on a sample of the model's own training shots
and on the 2M held-out test shots every E5 result uses:
  * positives (shots where the base matcher is wrong): count and rate;
  * the training loss (pos-weighted BCE, as in train.py) against the best constant predictor, and a
    Platt-calibrated unweighted BCE against the entropy of the base rate;
  * ranking quality: ROC AUC, average precision, precision and net fixes (right flips minus wrong flips)
    in the top 0.01% ... 5% of shots, and the best net achievable at any threshold;
  * score quantiles for positive and negative shots;
  * triage: send the top fraction of shots, by the learned score, by the free "plain and correlated matching
    disagree" signal, or by both, to Tesseract, as in TRIAGE.md. Tesseract runs only on shots that some signal
    escalates (or comes from a full per-shot cache, --tess-cache), so the numbers are exact.

Usage (GPU):
  python diag.py results/e05/models/<model>.pt [...] --tess-workers 14
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from train import ResidualDecoder, Volumes, logits, provenance  # noqa: E402
from triage import matching_with_weights, order_from, tesseract_predictions  # noqa: E402

from qwb.referees import qec, stats  # noqa: E402

TOP = [1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 5e-2]
TRIAGE_FRACTIONS = [1e-3, 2e-3, 5e-3, 1e-2, 2e-2]


def auc(score: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score))
    s = score[order]
    # average ranks over ties
    r = np.arange(1, len(s) + 1, dtype=np.float64)
    _, start, counts = np.unique(s, return_index=True, return_counts=True)
    for st, c in zip(start, counts):
        if c > 1:
            r[st:st + c] = r[st:st + c].mean()
    ranks[order] = r
    npos = y.sum()
    nneg = len(y) - npos
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / max(npos * nneg, 1))


def average_precision(score: np.ndarray, y: np.ndarray) -> float:
    o = np.argsort(-score, kind="stable")
    yy = y[o]
    tp = np.cumsum(yy)
    prec = tp / np.arange(1, len(yy) + 1)
    return float((prec * yy).sum() / max(yy.sum(), 1))


def bce(logit: np.ndarray, y: np.ndarray, pos_weight: float = 1.0) -> float:
    lp = -np.logaddexp(0, -logit)   # log sigmoid
    ln = -np.logaddexp(0, logit)    # log (1 - sigmoid)
    return float(-(pos_weight * y * lp + (1 - y) * ln).mean())


def platt(logit: np.ndarray, y: np.ndarray, iters: int = 50) -> tuple[float, float]:
    """Fit sigmoid(a * logit + b) to y by Newton's method (unweighted log loss)."""
    a, b = 1.0, 0.0
    x = logit.astype(np.float64)
    yf = y.astype(np.float64)
    for _ in range(iters):
        z = np.clip(a * x + b, -50, 50)
        p = 1 / (1 + np.exp(-z))
        g = np.array([((p - yf) * x).sum(), (p - yf).sum()])
        w = p * (1 - p)
        h = np.array([[(w * x * x).sum(), (w * x).sum()], [(w * x).sum(), w.sum()]]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(h, g)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-8:
            break
    return float(a), float(b)


def entropy(r: float) -> float:
    return float(-(r * np.log(r) + (1 - r) * np.log(1 - r))) if 0 < r < 1 else 0.0


def ranking(score: np.ndarray, y: np.ndarray) -> dict:
    n = len(y)
    o = np.argsort(-score, kind="stable")
    yy = y[o].astype(np.int64)
    tp = np.cumsum(yy)
    net = 2 * tp - np.arange(1, n + 1)  # right flips minus wrong flips if the top k were flipped
    best_k = int(np.argmax(net)) + 1
    if net[best_k - 1] <= 0:  # no threshold helps: the best choice is never to flip
        best_k = 0
    top = []
    for f in TOP:
        k = max(1, int(round(f * n)))
        top.append({"fraction": f, "shots": k, "base_wrong": int(tp[k - 1]), "precision": float(tp[k - 1] / k),
                    "net_fixes_if_flipped": int(net[k - 1])})
    return {"auc": auc(score, y.astype(bool)), "average_precision": average_precision(score, y.astype(bool)),
            "top": top, "best_net_any_threshold": {"shots_flipped": best_k, "net_fixes": int(net[best_k - 1]) if best_k else 0},
            "lift_at_0.1pct": top[3]["precision"] / max(float(y.mean()), 1e-12)}


def quantiles(x: np.ndarray) -> dict:
    qs = [0.01, 0.1, 0.5, 0.9, 0.99, 0.999]
    return {str(q): float(v) for q, v in zip(qs, np.quantile(x, qs))} if len(x) else {}


def describe(lg: np.ndarray, y: np.ndarray, pos_weight: float, ab: tuple[float, float] | None) -> dict:
    r = min(max(float(y.mean()), 1e-9), 1 - 1e-9)
    const_w = np.log(pos_weight * r / (1 - r))  # best constant logit under the pos-weighted loss
    out = {"shots": int(len(y)), "positives": int(y.sum()), "positive_rate": r,
           "loss_weighted": {"model": bce(lg, y, pos_weight), "best_constant": bce(np.full_like(lg, const_w), y, pos_weight)},
           "score_quantiles": {"positives": quantiles(lg[y]), "negatives": quantiles(lg[~y])},
           "ranking": ranking(lg, y)}
    if ab is not None:
        out["loss_calibrated"] = {"model": bce(ab[0] * lg + ab[1], y), "constant_entropy": entropy(r), "platt_ab": list(ab)}
    return out


class Escalator:
    """Tesseract's answer on demand for chosen test shots; decodes only shots not yet known."""

    def __init__(self, circuit, det, n_obs, workers, cache: Path | None, partial: Path | None = None):
        self.dem = circuit.detector_error_model(decompose_errors=False)
        self.partial = partial
        self.det, self.n_obs, self.workers = det, n_obs, workers
        self.known = np.zeros(len(det), dtype=bool)
        self.pred = np.zeros((len(det), n_obs), dtype=bool)
        self.seconds = 0.0
        self.full = False
        if cache is not None and cache.exists():
            st = np.load(cache)
            if "tesseract" in st.files and len(st["tesseract"]) == len(det):
                self.pred[:] = st["tesseract"].astype(bool)
                self.known[:] = True
                self.full = True
                print(f"tesseract from full cache {cache}", flush=True)
        if not self.full and partial is not None and partial.exists():
            st = np.load(partial)
            if len(st["known"]) == len(det):
                self.known[:], self.pred[:] = st["known"], st["pred"]
                print(f"tesseract known for {self.known.sum()} shots from {partial}", flush=True)

    def get(self, idx: np.ndarray) -> np.ndarray:
        need = idx[~self.known[idx]]
        if len(need):
            t0 = time.perf_counter()
            print(f"tesseract on {len(need)} escalated test shots, {self.workers} workers", flush=True)
            self.pred[need] = tesseract_predictions(self.dem, self.det[need], self.n_obs, workers=self.workers)
            self.known[need] = True
            self.seconds += time.perf_counter() - t0
            if self.partial is not None:
                self.partial.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.partial.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, known=self.known, pred=self.pred)
                os.replace(tmp, self.partial)
        return self.pred[idx]


def partial_cache(key, test_shots: int, test_seed: int = 2000) -> Path:
    d, r, p, b = key
    seed = "" if test_seed == 2000 else f"-s{test_seed}"
    return ROOT / ".data" / "triage" / f"tess-partial-d{d}-r{r}-p{p}-{b}-{test_shots}{seed}.npz"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--test-shots", type=int, default=2_000_000)
    ap.add_argument("--test-seed", type=int, default=2000,
                    help="2000 is the held-out set every E5 result uses; another seed gives fresh confirmation shots")
    ap.add_argument("--train-sample", type=int, default=2_000_000, help="shots from the start of each model's training seed")
    ap.add_argument("--tess-workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--tess-cache", type=Path, default=None, help="triage.py .npz with full per-shot Tesseract answers")
    ap.add_argument("--no-triage", action="store_true")
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--label", default="diag")
    args = ap.parse_args()
    t_start = time.perf_counter()
    circuits: dict = {}
    report = {"models": {}, "config": {k: str(v) for k, v in vars(args).items()}}
    out_path = ROOT / "results" / "e05" / f"diag-{args.label}.json"

    for mpath in args.models:
        ck = torch.load(mpath, weights_only=False, map_location="cpu")
        key = (ck["distance"], ck["rounds"], ck["p"], ck["basis"])
        correlated = ck["base"] == "correlated"
        if key not in circuits:
            circuit = qec.si1000_memory(ck["distance"], ck["rounds"], ck["p"], basis=ck["basis"])
            dem = circuit.detector_error_model(decompose_errors=True)
            idx, grid = qec.detector_grid(circuit)
            test = qec.sample(circuit, args.test_shots, seed=args.test_seed)
            plain, _ = matching_with_weights(dem, test.detectors, correlated=False)
            corr, corr_w = matching_with_weights(dem, test.detectors, correlated=True)
            # training-seed sample: the first shots of the packed training draw (train.py --packed, chunk 5M)
            sampler = circuit.compile_detector_sampler(seed=1000)
            d, o = sampler.sample(min(5_000_000, max(args.train_sample, 1)), separate_observables=True, bit_packed=True)
            d = d[:args.train_sample]
            o = np.unpackbits(o[:args.train_sample], axis=1, count=circuit.num_observables, bitorder="little").astype(bool)
            import pymatching
            mp = pymatching.Matching.from_detector_error_model(dem)
            mc = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
            tr_plain = mp.decode_batch(d, bit_packed_shots=True).astype(bool)
            tr_corr = mc.decode_batch(d, bit_packed_shots=True, enable_correlations=True).astype(bool)
            circuits[key] = dict(circuit=circuit, idx=idx, grid=grid, test=test, plain=plain, corr=corr, corr_w=corr_w,
                                 packed_te=np.packbits(test.detectors, axis=1, bitorder="little"),
                                 tr_det=d, tr_obs=o, tr_plain=tr_plain, tr_corr=tr_corr, esc=None)
            print(f"d={key[0]}: test {len(test.observables)} shots, train sample {len(d)}", flush=True)
        c = circuits[key]
        circuit, test = c["circuit"], c["test"]
        model = ResidualDecoder(tuple(ck["grid"]), ck["n_obs"], ck["width"])
        model.load_state_dict(ck["model"])
        model.to(args.device)
        vol = Volumes(c["idx"], c["grid"], args.device, packed_detectors=circuit.num_detectors)

        base_tr = c["tr_corr"] if correlated else c["tr_plain"]
        y_tr = np.any(base_tr != c["tr_obs"], axis=1)
        lg_tr = logits(model, vol, torch.from_numpy(c["tr_det"]), torch.from_numpy(base_tr.astype(np.float32)),
                       batch=args.batch, device=args.device).max(axis=1)
        base_te = c["corr"] if correlated else c["plain"]
        y_te = np.any(base_te != test.observables, axis=1)
        lg_te = logits(model, vol, torch.from_numpy(c["packed_te"]), torch.from_numpy(base_te.astype(np.float32)),
                       batch=args.batch, device=args.device).max(axis=1)
        r_tr = max(float(y_tr.mean()), 1e-9)
        pw = float(np.sqrt((1 - r_tr) / r_tr))  # train.py's default weighting, from the training-seed positive rate
        ab = platt(lg_tr, y_tr)
        res = {"base": ck["base"], "distance": ck["distance"], "train_shots": ck["train_shots"],
               "saved_threshold": ck.get("threshold"), "pos_weight": pw,
               "train_sample": describe(lg_tr, y_tr, pw, ab), "test": describe(lg_te, y_te, pw, ab)}
        res["test"]["shots_above_saved_threshold"] = int((lg_te > ck.get("threshold", 1e9)).sum())

        if not args.no_triage:
            if c["esc"] is None:
                c["esc"] = Escalator(circuit, test.detectors, ck["n_obs"], args.tess_workers,
                                     args.tess_cache if args.test_seed == 2000 else None,
                                     partial_cache(key, args.test_shots, args.test_seed))
            esc = c["esc"]
            rng = np.random.default_rng(7)
            disagree = np.any(c["plain"] != c["corr"], axis=1).astype(np.float64)
            corr_wrong = np.any(c["corr"] != test.observables, axis=1)
            orders = {"disagree": order_from(disagree, c["corr_w"], rng=rng),
                      "learned": order_from(lg_te.astype(np.float64), rng=rng),
                      "learned+disagree": order_from(disagree, lg_te.astype(np.float64), rng=rng)}
            n = len(corr_wrong)
            kmax = int(round(max(TRIAGE_FRACTIONS) * n))
            union = np.unique(np.concatenate([o[:kmax] for o in orders.values()]))
            esc.get(union)
            tess_wrong_partial = np.zeros(n, dtype=bool)
            tess_wrong_partial[union] = np.any(esc.pred[union] != test.observables[union], axis=1)
            tri = {"base": "correlated_matching", "base_errors": int(corr_wrong.sum()), "rows": []}
            if esc.full:
                tw = np.any(esc.pred != test.observables, axis=1)
                tri["tesseract_errors_all_shots"] = int(tw.sum())
            for f in TRIAGE_FRACTIONS:
                k = int(round(f * n))
                row = {"fraction": f}
                wrongs = {}
                for s, o in orders.items():
                    w = corr_wrong.copy()
                    w[o[:k]] = tess_wrong_partial[o[:k]]
                    wrongs[s] = w
                    row[s] = int(w.sum())
                row["learned_vs_disagree"] = stats.mcnemar(wrongs["learned"], wrongs["disagree"])
                row["learned+disagree_vs_disagree"] = stats.mcnemar(wrongs["learned+disagree"], wrongs["disagree"])
                tri["rows"].append(row)
            tri["tesseract_seconds_so_far"] = round(esc.seconds, 1)
            res["triage_test"] = tri
        report["models"][Path(mpath).name] = res
        report["provenance"] = provenance(test.detectors)
        report["wall_seconds"] = round(time.perf_counter() - t_start, 1)
        out_path.write_text(json.dumps(report, indent=1))
        te, tr = res["test"], res["train_sample"]
        print(f"\n== {Path(mpath).name}\n base={ck['base']} pos_weight={pw:.1f}")
        for nm, s in (("train", tr), ("test", te)):
            rk = s["ranking"]
            print(f" {nm:5s} positives {s['positives']} ({s['positive_rate']:.5f})  weighted loss {s['loss_weighted']['model']:.5f}"
                  f" vs constant {s['loss_weighted']['best_constant']:.5f}  calibrated {s['loss_calibrated']['model']:.6f}"
                  f" vs {s['loss_calibrated']['constant_entropy']:.6f}  AUC {rk['auc']:.4f}  AP {rk['average_precision']:.4f}"
                  f"  best net {rk['best_net_any_threshold']}")
            print("        top: " + "  ".join(f"{t['fraction']:.4%}: {t['base_wrong']}/{t['shots']} ({t['precision']:.2f})" for t in rk["top"]))
        if "triage_test" in res:
            for row in res["triage_test"]["rows"]:
                print(f"  triage {row['fraction']:.3%}: disagree {row['disagree']}  learned {row['learned']}"
                      f"  learned+disagree {row['learned+disagree']}  (p={row['learned+disagree_vs_disagree']['p_value']:.3g})", flush=True)
        del model
        torch.cuda.empty_cache() if args.device.startswith("cuda") else None
    print(f"wrote {out_path.relative_to(ROOT)} in {time.perf_counter() - t_start:.0f}s")


if __name__ == "__main__":
    main()
