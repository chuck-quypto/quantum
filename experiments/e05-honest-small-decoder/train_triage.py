"""E5c follow-up: train the network on the triage target "correlated matching differs from Tesseract".

The E5 residual model is trained to predict "the base matcher is wrong" and is judged by flipping that matcher.
At distance 7 on a correlated-matching base it never flips (see diag.py): flipping needs >50% precision among
flipped shots, while correlated matching is wrong on only 0.18% of shots. Triage (TRIAGE.md) needs something
easier: rank shots so that the top 1% holds as many as possible of the shots where Tesseract would change the
answer. This script trains for that target directly.

Stage "labels" (CPU): sample fresh shots (seed 4000, never used by any other E5 run), decode with plain and
correlated matching and with Tesseract (same settings as baselines.py), and save the per-shot answers.
Resumable: progress is saved after every block.
Stage "train" (GPU): train ResidualDecoder (input: detection events + correlated matching's answer) on
target = any(correlated != Tesseract), from scratch and/or initialised from a saved E5 model, then score the
same 2M held-out test shots and run the triage comparison against the free "disagree" signal (diag.py's code;
Tesseract runs only on escalated test shots, sharing diag.py's per-shot cache).

Usage:
  python train_triage.py labels --label-shots 4000000 --workers 14
  python train_triage.py train --label-shots 4000000 --init results/e05/models/<d7 corrbase>.pt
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
from diag import TRIAGE_FRACTIONS, Escalator, describe, partial_cache  # noqa: E402
from train import ResidualDecoder, Volumes, fit, logits, provenance  # noqa: E402
from triage import matching_with_weights, order_from, tesseract_predictions  # noqa: E402

from qwb.referees import qec, stats  # noqa: E402

LABEL_SEED = 4000
BLOCK = 100_000


def label_path(d, r, p, b, n) -> Path:
    return ROOT / ".data" / "triage" / f"labels-d{d}-r{r}-p{p}-{b}-s{LABEL_SEED}-{n}.npz"


def make_labels(args, circuit) -> Path:
    import pymatching
    path = label_path(args.distance, args.rounds, args.p, args.basis, args.label_shots)
    path.parent.mkdir(parents=True, exist_ok=True)
    det, _, obs = qec.sample_packed(circuit, args.label_shots, seed=LABEL_SEED)  # pred from plain matching, recomputed below
    n_obs = circuit.num_observables
    dem = circuit.detector_error_model(decompose_errors=True)
    mp = pymatching.Matching.from_detector_error_model(dem)
    mc = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
    if path.exists():
        st = dict(np.load(path))
        done = int(st["done"])
        print(f"resuming labels at {done}/{args.label_shots}", flush=True)
    else:
        st = {"plain": mp.decode_batch(det, bit_packed_shots=True).astype(np.uint8),
              "corr": mc.decode_batch(det, bit_packed_shots=True, enable_correlations=True).astype(np.uint8),
              "obs": obs.astype(np.uint8), "tess": np.zeros((args.label_shots, n_obs), dtype=np.uint8),
              "tess_seconds": np.array(0.0)}
        done = 0
    tdem = circuit.detector_error_model(decompose_errors=False)
    t_run = time.perf_counter()
    while done < args.label_shots:
        k = min(BLOCK * args.workers // 7 or BLOCK, args.label_shots - done)
        t0 = time.perf_counter()
        dense = np.unpackbits(det[done:done + k], axis=1, count=circuit.num_detectors, bitorder="little").astype(bool)
        st["tess"][done:done + k] = tesseract_predictions(tdem, dense, n_obs, workers=args.workers)
        st["tess_seconds"] = np.array(float(st["tess_seconds"]) + time.perf_counter() - t0)
        done += k
        st["done"] = np.array(done)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **st)
        os.replace(tmp, path)
        el = time.perf_counter() - t_run
        differ = np.any(st["corr"][:done] != st["tess"][:done], axis=1).mean()
        print(f"labels {done}/{args.label_shots}  {el:.0f}s this run  corr!=tess {differ:.5f}", flush=True)
    return path


def train_and_eval(args, circuit) -> None:
    path = label_path(args.distance, args.rounds, args.p, args.basis, args.label_shots)
    st = np.load(path)
    if int(st["done"]) < args.label_shots:
        raise SystemExit(f"labels incomplete: {int(st['done'])}/{args.label_shots}")
    det_np, _, _ = qec.sample_packed(circuit, args.label_shots, seed=LABEL_SEED)
    corr = st["corr"].astype(bool)
    tess = st["tess"].astype(bool)
    obs = st["obs"].astype(bool)
    y = np.any(corr != tess, axis=1)
    print(f"label shots {len(y)}: corr!=tess {y.sum()} ({y.mean():.5f}); corr wrong {np.any(corr != obs, axis=1).sum()}, "
          f"tess wrong {np.any(tess != obs, axis=1).sum()}", flush=True)
    n_val = len(y) // 10
    det_t = torch.from_numpy(det_np)
    m_t = torch.from_numpy(corr.astype(np.float32))
    y_t = torch.from_numpy(y[:, None].repeat(circuit.num_observables, axis=1).astype(np.float32))
    idx, grid = qec.detector_grid(circuit)
    vol = Volumes(idx, grid, args.device, packed_detectors=circuit.num_detectors)
    n_obs = circuit.num_observables

    # the same 2M held-out test shots as every E5 result
    test = qec.sample(circuit, args.test_shots, seed=2000)
    dem = circuit.detector_error_model(decompose_errors=True)
    plain_te, _ = matching_with_weights(dem, test.detectors, correlated=False)
    corr_te, corr_w = matching_with_weights(dem, test.detectors, correlated=True)
    packed_te = torch.from_numpy(np.packbits(test.detectors, axis=1, bitorder="little"))
    y_te = np.any(corr_te != test.observables, axis=1)  # filled in with Tesseract below where known
    corr_wrong = y_te.copy()
    esc = Escalator(circuit, test.detectors, n_obs, args.workers,
                    args.tess_cache, partial_cache((args.distance, args.rounds, args.p, args.basis), args.test_shots))
    disagree = np.any(plain_te != corr_te, axis=1).astype(np.float64)

    out_path = ROOT / "results" / "e05" / f"triage-target-d{args.distance}-{args.label_shots}-{args.tag}.json"
    report = {"config": {k: str(v) for k, v in vars(args).items()}, "label_shots": int(len(y)),
              "label_positives": int(y.sum()), "label_tess_seconds": float(st["tess_seconds"]),
              "provenance": provenance(test.detectors), "runs": {}}
    variants = [v for v in args.variants]
    for var in variants:
        torch.manual_seed(0)
        model = ResidualDecoder(grid, n_obs, 32)
        lr = args.lr
        if var == "finetune":
            ck = torch.load(args.init, weights_only=False, map_location="cpu")
            model.load_state_dict(ck["model"])
            lr = args.lr_finetune
        rare = max(float(y[:-n_val].mean()), 1e-6)
        pw = float(np.sqrt((1 - rare) / rare))
        t0 = time.perf_counter()
        fit(model, vol, det_t[:-n_val], m_t[:-n_val], y_t[:-n_val], epochs=args.epochs, batch=args.batch, lr=lr,
            device=args.device, seed=0, pos_weight=pw,
            ckpt=ROOT / ".ckpt" / f"triage-{var}-d{args.distance}-{args.label_shots}-{args.tag}.pt")
        train_s = time.perf_counter() - t0
        lg_va = logits(model, vol, det_t[-n_val:], m_t[-n_val:], batch=8192, device=args.device).max(axis=1)
        lg_te = logits(model, vol, packed_te, torch.from_numpy(corr_te.astype(np.float32)), batch=8192,
                       device=args.device).max(axis=1).astype(np.float64)
        rng = np.random.default_rng(7)
        orders = {"disagree": order_from(disagree, corr_w, rng=rng), "learned": order_from(lg_te, rng=rng),
                  "learned+disagree": order_from(disagree, lg_te, rng=rng)}
        n = len(lg_te)
        kmax = int(round(max(TRIAGE_FRACTIONS) * n))
        union = np.unique(np.concatenate([o[:kmax] for o in orders.values()]))
        esc.get(union)
        tess_wrong = np.zeros(n, dtype=bool)
        tess_wrong[union] = np.any(esc.pred[union] != test.observables[union], axis=1)
        rows = []
        for f in TRIAGE_FRACTIONS:
            k = int(round(f * n))
            row, wr = {"fraction": f}, {}
            for s, o in orders.items():
                w = corr_wrong.copy()
                w[o[:k]] = tess_wrong[o[:k]]
                wr[s] = w
                row[s] = int(w.sum())
            row["learned_vs_disagree"] = stats.mcnemar(wr["learned"], wr["disagree"])
            row["learned+disagree_vs_disagree"] = stats.mcnemar(wr["learned+disagree"], wr["disagree"])
            rows.append(row)
        y_va = y[-n_val:]
        run = {"lr": lr, "pos_weight": pw, "train_seconds": round(train_s, 1),
               "validation": describe(lg_va, y_va, pw, None), "triage_test": {"base_errors": int(corr_wrong.sum()), "rows": rows}}
        report["runs"][var] = run
        if args.save_models:
            mdir = ROOT / "results" / "e05" / "models"
            mdir.mkdir(parents=True, exist_ok=True)
            mp = mdir / f"triage-target-d{args.distance}-{args.label_shots}-{args.tag}-{var}.pt"
            torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "grid": list(grid), "n_obs": n_obs,
                        "width": 32, "base": "correlated", "target": "corr_differs_from_tesseract",
                        "distance": args.distance, "rounds": args.rounds, "p": args.p, "basis": args.basis,
                        "train_shots": args.label_shots, "packed": True, "seed": 0, "kind": var}, mp)
            run["model_file"] = str(mp.relative_to(ROOT))
        out_path.write_text(json.dumps(report, indent=1))
        va = run["validation"]["ranking"]
        print(f"\n== {var}: {train_s:.0f}s  validation positives {run['validation']['positives']}  AUC {va['auc']:.4f}  "
              f"AP {va['average_precision']:.4f}", flush=True)
        for r in rows:
            print(f"  triage {r['fraction']:.3%}: disagree {r['disagree']}  learned {r['learned']}  learned+disagree "
                  f"{r['learned+disagree']}  (p vs disagree {r['learned_vs_disagree']['p_value']:.3g} / "
                  f"{r['learned+disagree_vs_disagree']['p_value']:.3g})", flush=True)
    print(f"wrote {out_path.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["labels", "train"])
    ap.add_argument("--distance", type=int, default=7)
    ap.add_argument("--rounds", type=int, default=0)
    ap.add_argument("--p", type=float, default=0.003)
    ap.add_argument("--basis", default="z")
    ap.add_argument("--label-shots", type=int, default=4_000_000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--test-shots", type=int, default=2_000_000)
    ap.add_argument("--tess-cache", type=Path, default=None)
    ap.add_argument("--init", default="results/e05/models/d7-r7-p0.003-z-30000000-corrbase-packed-w5-e4-b4096-lr0.002-w32-model-s0.pt")
    ap.add_argument("--variants", nargs="+", default=["finetune", "scratch"])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lr-finetune", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--save-models", action="store_true")
    args = ap.parse_args()
    args.rounds = args.rounds or args.distance
    os.chdir(ROOT)
    circuit = qec.si1000_memory(args.distance, args.rounds, args.p, basis=args.basis)
    if args.stage == "labels":
        make_labels(args, circuit)
    else:
        (ROOT / ".ckpt").mkdir(exist_ok=True)
        train_and_eval(args, circuit)


if __name__ == "__main__":
    main()
