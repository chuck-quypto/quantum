"""E5b: decoder triage. Decode every shot with a fast matcher, send only the doubtful shots to Tesseract.

Question: how much of Tesseract's accuracy can be had while escalating only a small fraction of shots,
and does a learned score pick those shots better than signals that cost nothing?

For each ranking signal and each escalation fraction f, the decoder is
    prediction = base matcher's answer, replaced by Tesseract's answer on the top-f shots by the signal.
Base is plain or correlated matching. Signals:
  * disagree      plain and correlated matching give different answers (ties broken by correlated weight)
  * corr_weight   weight of correlated matching's solution (heavier = more errors = more doubt)
  * plain_weight  weight of plain matching's solution
  * n_events      number of detection events
  * learned       the E5 residual network's logit that plain matching is wrong (sim only, with --model or --learn)
  * learned+dis   disagreement first, then the learned logit
Controls: random escalation (one seeded draw plus its exact expectation) and an oracle that escalates exactly
the shots where base and Tesseract differ (the fewest escalations that reach Tesseract's error).

Per-shot predictions of the slow decoders are cached (.data/triage/), so reruns only redo the cheap parts.
A learned arm only counts if it beats the best free signal in a paired test at the same fraction.

Usage (Ubuntu CPU box; use .venv/bin/python, never uv run there):
  python triage.py --distance 5 --test-shots 2000000 --workers 12                       # free signals
  python triage.py --distance 5 --test-shots 2000000 --learn 10000000 --workers 12      # + retrained 10M model
  python triage.py --distance 5 --test-shots 2000000 --model path/to/state.pt           # + given model
  python triage.py --willow /path/to/willow/d5_folder --workers 12                      # Willow test split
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

from qwb.ledger import Entry, Ledger
from qwb.referees import qec, stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "experiments" / "e06-willow-finetune"))

FRACTIONS = [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
TEST_FRACTIONS = [0.01, 0.05, 0.2]


def matching_with_weights(dem: stim.DetectorErrorModel, det: np.ndarray, *, correlated: bool):
    m = pymatching.Matching.from_detector_error_model(dem, enable_correlations=correlated)
    kw = {"enable_correlations": True} if correlated else {}
    pred, w = m.decode_batch(det, return_weights=True, **kw)
    return pred.astype(bool), np.asarray(w, dtype=np.float64)


def _tess_chunk(args):
    dem_str, det, n_obs, det_beam, pqlimit = args
    from tesseract_decoder import tesseract

    dem = stim.DetectorErrorModel(dem_str)
    decoder = tesseract.TesseractConfig(dem=dem, pqlimit=pqlimit, det_beam=det_beam,
                                        beam_climbing=True, no_revisit_dets=True).compile_decoder()
    out = np.empty((len(det), n_obs), dtype=bool)
    for i, d in enumerate(det):
        out[i] = decoder.decode(d)
    return out


def tesseract_predictions(dem: stim.DetectorErrorModel, det: np.ndarray, n_obs: int, *, workers: int,
                          det_beam: int = 15, pqlimit: int = 200_000) -> np.ndarray:
    """Same settings as baselines.py. Chunks are small so progress can be logged."""
    from concurrent.futures import ProcessPoolExecutor

    s = str(dem)
    chunks = np.array_split(det, max(1, workers * 16))
    parts, t0 = [], time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, part in enumerate(ex.map(_tess_chunk, [(s, c, n_obs, det_beam, pqlimit) for c in chunks if len(c)])):
            parts.append(part)
            if k % max(1, len(chunks) // 16) == 0:
                done = sum(len(p) for p in parts)
                el = time.perf_counter() - t0
                print(f"  tesseract {done}/{len(det)} shots, {el:.0f}s, eta {el * (len(det) - done) / max(done, 1):.0f}s", flush=True)
    return np.concatenate(parts, axis=0)


def _pack(pred: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return np.concatenate([pred.astype(np.float64), weight[:, None]], axis=1)


def _cached(path: Path, key: str, fn):
    store = dict(np.load(path)) if path.exists() else {}
    if key not in store:
        t0 = time.perf_counter()
        val = fn()
        store = dict(np.load(path)) if path.exists() else {}
        store[key] = val
        store[f"{key}__seconds"] = np.array(time.perf_counter() - t0)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **store)
        os.replace(tmp, path)
        print(f"cached {key} in {float(store[f'{key}__seconds']):.1f}s", flush=True)
    return store[key], float(store.get(f"{key}__seconds", np.nan))


def learned_scores(circuit, det_test: np.ndarray, plain_test: np.ndarray, *, model_path: Path | None, learn: int,
                   device: str, epochs: int, batch: int, seed: int, cache_dir: Path) -> tuple[np.ndarray, dict]:
    import torch

    from train import ResidualDecoder, Volumes, fit, logits

    idx, grid = qec.detector_grid(circuit)
    n_obs = circuit.num_observables
    model = ResidualDecoder(grid, n_obs, 32)
    volumes = Volumes(idx, grid, device)
    info: dict = {}
    if model_path is None:
        model_path = cache_dir / f"model-{circuit.num_detectors}det-{learn}-s{seed}.pt"
        if not model_path.exists():
            t0 = time.perf_counter()
            train = qec.sample(circuit, learn, seed=1000)  # same training seed as train.py; test seed 2000 never seen
            plain = qec.matching_predictions(circuit, train.detectors)
            det_t = torch.from_numpy(train.detectors.view(np.uint8))
            m_t = torch.from_numpy(plain.astype(np.float32))
            y_t = torch.from_numpy((plain ^ train.observables).astype(np.float32))
            del train
            rare = float(y_t.sum()) / y_t.numel()
            fit(model, volumes, det_t, m_t, y_t, epochs=epochs, batch=batch, lr=2e-3, device=device, seed=seed,
                pos_weight=float(np.sqrt((1 - rare) / max(rare, 1e-9))), ckpt=cache_dir / f"fit-{circuit.num_detectors}det-{learn}-s{seed}.ckpt")
            torch.save(model.state_dict(), model_path)
            info["train_seconds"] = round(time.perf_counter() - t0, 1)
            del det_t, m_t, y_t
    try:
        st = torch.load(model_path, map_location=device, weights_only=True)
    except Exception:  # train.py checkpoints carry torch.__version__ (a TorchVersion) in their provenance
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            st = torch.load(model_path, map_location=device, weights_only=True)
    if isinstance(st, dict) and "model" in st and not any(k.startswith("conv") for k in st):
        st = st["model"]
    model.load_state_dict(st)
    model.to(device)
    info.update({"model_path": str(model_path), "train_shots": learn or None})
    t0 = time.perf_counter()
    lg = logits(model, volumes, torch.from_numpy(det_test.view(np.uint8)), torch.from_numpy(plain_test.astype(np.float32)),
                batch=8192, device=device)
    info["score_seconds"] = round(time.perf_counter() - t0, 1)
    return lg.max(axis=1).astype(np.float64), info


def order_from(*keys: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Indices sorted by descending keys (first key most significant), ties broken at random."""
    tiebreak = rng.random(len(keys[0]))
    return np.lexsort((tiebreak, *[-k for k in reversed(keys)]))


def curve(order: np.ndarray, base_wrong: np.ndarray, tess_wrong: np.ndarray) -> tuple[list, dict]:
    n = len(order)
    rows, wrong_at = [], {}
    for f in FRACTIONS:
        k = int(round(f * n))
        w = base_wrong.copy()
        sel = order[:k]
        w[sel] = tess_wrong[sel]
        e = int(w.sum())
        rows.append({"fraction": f, "escalated": k, "errors": e, "error_rate": e / n, "wilson95": stats.wilson(e, n)})
        wrong_at[f] = w
    return rows, wrong_at


def gap_recovered(rows: list, base_err: float, tess_err: float) -> list:
    for r in rows:
        r["gap_recovered"] = (base_err - r["error_rate"]) / (base_err - tess_err) if base_err != tess_err else None
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--distance", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=0)
    ap.add_argument("--p", type=float, default=0.003)
    ap.add_argument("--basis", choices=["z", "x"], default="z")
    ap.add_argument("--test-shots", type=int, default=2_000_000)
    ap.add_argument("--willow", type=Path, default=None, help="Willow experiment folder; uses its test split and DEM")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--model", type=Path, default=None, help="state dict of a train.py ResidualDecoder (plain-matching base)")
    ap.add_argument("--learn", type=int, default=0, help="train a model on this many shots if --model is not given")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-tesseract", action="store_true", help="only cache the cheap parts (for timing)")
    ap.add_argument("--time-escalated", type=int, default=0,
                    help="time Tesseract (one worker) on up to this many escalated shots per signal at 1%% and 5%%: "
                         "doubtful shots may cost more than the average shot")
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    if args.label and not __import__("re").fullmatch(r"[A-Za-z0-9._-]+", args.label):
        raise ValueError("bad --label")

    t_start = time.perf_counter()
    rng = np.random.default_rng(7)
    if args.willow:
        from willow_data import load_willow_folder

        split = load_willow_folder(args.willow)
        circuit, dem, det, obs = split.circuit, split.dem, split.det_test, split.obs_test
        # <patch>/<basis>/<rounds>: the last part alone (r10) is the same for d5 and d7, which would share a cache
        name = "triage-willow-" + "-".join(Path(args.willow).resolve().parts[-3:])
        rounds = None
    else:
        rounds = args.rounds or args.distance
        circuit = qec.si1000_memory(args.distance, rounds, args.p, basis=args.basis)
        dem = circuit.detector_error_model(decompose_errors=True)
        test = qec.sample(circuit, args.test_shots, seed=2000)  # the same held-out shots as train.py and baselines.py
        det, obs = test.detectors, test.observables
        name = f"triage-d{args.distance}-r{rounds}-p{args.p}-{args.basis}-{args.test_shots}"
    n_obs = obs.shape[1]
    cache_dir = ROOT / ".data" / "triage"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{name}.npz"  # the label names the result, not the cached decodes
    if args.label:
        name += f"-{args.label}"
    print(f"{name}: {len(det)} shots, {circuit.num_detectors} detectors", flush=True)

    plain_pw, t_plain = _cached(cache, "plain_pw", lambda: _pack(*matching_with_weights(dem, det, correlated=False)))
    corr_pw, t_corr = _cached(cache, "corr_pw", lambda: _pack(*matching_with_weights(dem, det, correlated=True)))
    plain, plain_w = plain_pw[:, :-1] > 0.5, plain_pw[:, -1]
    corr, corr_w = corr_pw[:, :-1] > 0.5, corr_pw[:, -1]
    if args.skip_tesseract:
        print("skip-tesseract: stopping after the cheap parts", flush=True)
        return
    tess_dem = circuit.detector_error_model(decompose_errors=False) if not args.willow else dem
    had_tess = cache.exists() and "tesseract" in np.load(cache).files
    tess, t_tess = _cached(cache, "tesseract", lambda: tesseract_predictions(tess_dem, det, n_obs, workers=args.workers))
    # workers of the run that decoded; caches made before this was recorded are unknown (all 15 Dec runs used 20)
    tess_workers, _ = _cached(cache, "tesseract_workers", lambda: np.array(-1 if had_tess else args.workers))
    tess_workers = int(tess_workers)

    wrong = {"matching": np.any(plain != obs, axis=1), "correlated_matching": np.any(corr != obs, axis=1),
             "tesseract": np.any(tess != obs, axis=1)}
    disagree = np.any(plain != corr, axis=1).astype(np.float64)
    n_events = det.sum(axis=1).astype(np.float64)
    signals = {
        "disagree": order_from(disagree, corr_w, rng=rng),
        "corr_weight": order_from(corr_w, rng=rng),
        "plain_weight": order_from(plain_w, rng=rng),
        "n_events": order_from(n_events, rng=rng),
        "random": rng.permutation(len(det)),
    }
    learned_info = None
    if not args.willow and (args.model or args.learn):
        score, learned_info = learned_scores(circuit, det, plain, model_path=args.model, learn=args.learn, device=args.device,
                                             epochs=args.epochs, batch=args.batch, seed=0, cache_dir=cache_dir)
        signals["learned"] = order_from(score, rng=rng)
        signals["learned+disagree"] = order_from(disagree, score, rng=rng)

    timing = None
    if args.time_escalated:
        timing = {}
        sub_rng = np.random.default_rng(11)
        for sname in [s for s in ("disagree", "learned+disagree", "learned", "random") if s in signals]:
            for f in (0.01, 0.05):
                sel = signals[sname][:int(round(f * len(det)))]
                sel = sub_rng.choice(sel, size=min(args.time_escalated, len(sel)), replace=False)
                t0 = time.perf_counter()
                _tess_chunk((str(tess_dem), det[sel], n_obs, 15, 200_000))
                per = (time.perf_counter() - t0) / len(sel)
                timing[f"{sname}@{f}"] = {"shots_timed": int(len(sel)), "seconds_per_shot_one_worker": per}
                print(f"tesseract on {sname} top {f:.0%}: {per * 1e3:.2f} ms/shot (one worker, {len(sel)} shots)", flush=True)
    tess_err = float(wrong["tesseract"].mean())
    bases = {"matching": plain, "correlated_matching": corr}
    results: dict = {}
    for bname, bpred in bases.items():
        bw = wrong[bname]
        base_err = float(bw.mean())
        differs = np.any(bpred != tess, axis=1)
        out = {"base_error_rate": base_err, "tesseract_error_rate": tess_err,
               "base_vs_tesseract_differ_fraction": float(differs.mean()), "signals": {}}
        wrong_at_all = {}
        for sname, order in signals.items():
            rows, wrong_at = curve(order, bw, wrong["tesseract"])
            out["signals"][sname] = gap_recovered(rows, base_err, tess_err)
            wrong_at_all[sname] = wrong_at
        # oracle: escalate exactly the differing shots, then nothing else matters
        oracle_order = order_from(differs.astype(np.float64), rng=rng)
        rows, _ = curve(oracle_order, bw, wrong["tesseract"])
        out["signals"]["oracle"] = gap_recovered(rows, base_err, tess_err)
        out["random_expectation"] = [{"fraction": f, "error_rate": base_err + f * (tess_err - base_err)} for f in FRACTIONS]
        free = [s for s in ("disagree", "corr_weight", "plain_weight", "n_events")]
        tests = {}
        for f in TEST_FRACTIONS:
            best_free = min(free, key=lambda s: wrong_at_all[s][f].sum())
            t = {"best_free": best_free,
                 "best_free_vs_random": stats.mcnemar(wrong_at_all[best_free][f], wrong_at_all["random"][f]),
                 "best_free_vs_tesseract": stats.mcnemar(wrong_at_all[best_free][f], wrong["tesseract"])}
            for ls in ("learned", "learned+disagree"):
                if ls in wrong_at_all:
                    t[f"{ls}_vs_best_free"] = stats.mcnemar(wrong_at_all[ls][f], wrong_at_all[best_free][f])
            tests[str(f)] = t
        out["paired_tests"] = tests
        results[bname] = out
        print(f"\nbase={bname} err={base_err:.5f} tesseract={tess_err:.5f} differ={differs.mean():.4f}")
        print("fraction  " + "  ".join(f"{s[:12]:>12s}" for s in out["signals"]))
        for i, f in enumerate(FRACTIONS):
            print(f"{f:8.4f}  " + "  ".join(f"{out['signals'][s][i]['error_rate']:12.5f}" for s in out["signals"]), flush=True)

    wall = time.perf_counter() - t_start
    payload = {
        "config": {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, "rounds": rounds,
                   "noise": "Willow" if args.willow else "SI1000", "shots": len(det), "detectors": circuit.num_detectors},
        "decode_seconds": {"matching": t_plain, "correlated_matching": t_corr, "tesseract": t_tess,
                           "tesseract_workers": tess_workers,
                           "tesseract_per_shot_cpu_seconds": t_tess * tess_workers / len(det) if tess_workers > 0 else None},
        "error_rates": {k: {"error_rate": float(v.mean()), "errors": int(v.sum()), "wilson95": stats.wilson(int(v.sum()), len(v))}
                        for k, v in wrong.items()},
        "learned": learned_info,
        "escalated_tesseract_timing": timing,
        "bases": results,
        "wall_seconds": round(wall, 1),
    }
    out_path = ROOT / "results" / "e05" / f"{name}.json"
    out_path.write_text(json.dumps(payload, indent=1))
    Ledger().add(Entry(experiment="e05", run=name, model="triage", wall_seconds=round(wall, 1),
                       note=f"shots={len(det)} learned={'yes' if learned_info else 'no'}"))
    print(f"wrote {out_path.relative_to(ROOT)} in {wall:.0f}s")


if __name__ == "__main__":
    main()
