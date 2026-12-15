"""E9 hardware repeats (15 Dec 2026): kernel concentration at 4, 6 and 8 qubits with error bars.

The first hardware check (run.py, Part B) was one job, two sizes, no interval, and PCA fitted
on the 8 samples themselves (which leaves the 8th component as numerical noise, so it could
not go to 8 qubits). This script:

- keeps the same 8 digit samples (rng seed 7 over the 0/1 digits), but fits PCA and the
  [0, pi] scaling on all 360 zeros and ones, so every size uses real components;
- measures all 28 off-diagonal kernel entries at n = 4, 6 and 8 by the compute-uncompute
  overlap circuit, twice, interleaved entry by entry in the same job;
- reports the off-diagonal variance with two bootstrap intervals (shot noise only, and
  shot noise plus resampling of the 28 pairs), a shot-noise-debiased variance, and the
  same numbers for the exact kernel and an Aer simulation with the backend's noise model.

Steps: `rehearse` (Aer, no QPU) and `run` (QWB_ALLOW_QPU=1, through BudgetGuard), `analyze`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SIZES = (4, 6, 8)
N_SAMPLES = 8
SHOTS = 1024
REPEATS = 2
SEED_TRANSPILER = 11
PAIRS = [(i, j) for i in range(N_SAMPLES) for j in range(i + 1, N_SAMPLES)]


def outdir(backend_name: str) -> Path:
    d = ROOT / "results" / "e09" / "repeats" / backend_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_backend(name: str):
    if name.startswith("fake_"):
        from qiskit_ibm_runtime import fake_provider
        return getattr(fake_provider, "Fake" + name.removeprefix("fake_").capitalize())(), None
    from qiskit_ibm_runtime import QiskitRuntimeService
    svc = QiskitRuntimeService()
    return svc.backend(name), svc


def features(n: int) -> np.ndarray:
    digits = load_digits()
    mask = (digits.target == 0) | (digits.target == 1)
    X = digits.data[mask]
    idx = np.random.default_rng(7).choice(len(X), size=N_SAMPLES, replace=False)
    pca = PCA(n_components=n, random_state=7).fit(X)
    scaler = MinMaxScaler((0, np.pi)).fit(pca.transform(X))
    return np.clip(scaler.transform(pca.transform(X[idx])), 0, np.pi)


def feature_circuit(x: np.ndarray) -> QuantumCircuit:
    return zz_feature_map(len(x), reps=2, entanglement="linear").assign_parameters(x).decompose()


def overlap_circuit(xi: np.ndarray, xj: np.ndarray) -> QuantumCircuit:
    qc = feature_circuit(xi).compose(feature_circuit(xj).inverse())
    qc.measure_all()
    return qc


def exact_entries(X: np.ndarray) -> np.ndarray:
    states = [Statevector.from_instruction(feature_circuit(x)).data for x in X]
    return np.array([abs(np.vdot(states[i], states[j])) ** 2 for i, j in PAIRS])


def logical_circuits() -> tuple[list[tuple[int, int, int]], list[QuantumCircuit], dict[int, np.ndarray]]:
    """Interleaved order: for each pair, for each size, for each repeat."""
    feats = {n: features(n) for n in SIZES}
    exact = {n: exact_entries(feats[n]) for n in SIZES}
    meta, circs = [], []
    for p, (i, j) in enumerate(PAIRS):
        for n in SIZES:
            c = overlap_circuit(feats[n][i], feats[n][j])
            for r in range(REPEATS):
                meta.append((n, p, r))
                circs.append(c)
    return meta, circs, exact


def entries_from_counts(meta, counts_list) -> dict[int, np.ndarray]:
    """p(0..0) per (size, pair, repeat) -> {n: array[repeat, pair]}."""
    out = {n: np.full((REPEATS, len(PAIRS)), np.nan) for n in SIZES}
    for (n, p, r), counts in zip(meta, counts_list, strict=True):
        shots = sum(counts.values())
        out[n][r, p] = counts.get("0" * n, 0) / shots
    return out


def variance_stats(vals: np.ndarray, shots: int, *, n_boot: int = 4000, seed: int = 0) -> dict:
    """Off-diagonal variance with shot-noise and shot-plus-pair bootstrap intervals."""
    rng = np.random.default_rng(seed)
    var = float(vals.var())
    # Binomial shot noise adds E[p(1-p)/shots] to the variance of the estimates.
    noise = float(np.mean(vals * (1 - vals)) / shots)
    b_shot = rng.binomial(shots, np.clip(vals, 0, 1), size=(n_boot, len(vals))) / shots
    v_shot = b_shot.var(axis=1)
    pick = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    v_both = np.take_along_axis(b_shot, pick, axis=1).var(axis=1)
    return {
        "mean": round(float(vals.mean()), 6), "var": round(var, 8),
        "var_debiased": round(var - noise, 8), "shot_noise_var": round(noise, 8),
        "var_ci95_shot": [round(float(x), 8) for x in np.percentile(v_shot, [2.5, 97.5])],
        "var_ci95_shot_and_pairs": [round(float(x), 8) for x in np.percentile(v_both, [2.5, 97.5])],
    }


def summarize(entries: dict[int, np.ndarray], exact: dict[int, np.ndarray], shots: int) -> dict:
    out = {}
    for n in SIZES:
        reps = entries[n]
        pooled = reps.mean(axis=0)
        ex = exact[n]
        out[str(n)] = {
            "exact": {"mean": round(float(ex.mean()), 6), "var": round(float(ex.var()), 8)},
            "per_repeat": [variance_stats(reps[r], shots, seed=r) for r in range(len(reps))],
            "pooled": variance_stats(pooled, shots * len(reps), seed=99),
            "mae_vs_exact": round(float(np.abs(pooled - ex).mean()), 5),
            "repeat_to_repeat_mae": round(float(np.abs(reps[0] - reps[-1]).mean()), 5) if len(reps) > 1 else None,
            "corr_with_exact": round(float(np.corrcoef(pooled, ex)[0, 1]), 4),
        }
    return out


def table(summary: dict, label: str) -> str:
    rows = [f"| n | exact var | {label} var (pooled) | 95% CI shot | 95% CI shot+pairs | debiased var | MAE vs exact | corr |",
            "|---:|---:|---:|---|---|---:|---:|---:|"]
    for n, v in summary.items():
        p = v["pooled"]
        rows.append(f"| {n} | {v['exact']['var']:.6f} | {p['var']:.6f} | {p['var_ci95_shot'][0]:.6f} to "
                    f"{p['var_ci95_shot'][1]:.6f} | {p['var_ci95_shot_and_pairs'][0]:.6f} to "
                    f"{p['var_ci95_shot_and_pairs'][1]:.6f} | {p['var_debiased']:.6f} | {v['mae_vs_exact']:.4f} | "
                    f"{v['corr_with_exact']:.3f} |")
    return "\n".join(rows)


def transpile_all(circs, target):
    pm = generate_preset_pass_manager(optimization_level=3, target=target, seed_transpiler=SEED_TRANSPILER)
    return pm.run(circs)


def rehearse(backend_name: str) -> None:
    from qiskit_aer import AerSimulator

    from qwb.qpu import estimate_sampler_seconds

    backend, _ = get_backend(backend_name)
    meta, circs, exact = logical_circuits()
    t0 = time.perf_counter()
    tcircs = transpile_all(circs, backend.target)
    print(f"transpiled {len(tcircs)} circuits in {time.perf_counter() - t0:.0f}s", flush=True)
    est = estimate_sampler_seconds(tcircs, SHOTS, backend)
    print(f"estimate {est:.1f} QPU s for one job of {len(tcircs)} circuits x {SHOTS} shots", flush=True)
    results = {}
    for label, sim in (("ideal", AerSimulator()), ("noisy", AerSimulator.from_backend(backend))):
        res = sim.run(tcircs, shots=SHOTS, seed_simulator=7).result()
        ent = entries_from_counts(meta, [res.get_counts(i) for i in range(len(tcircs))])
        results[label] = summarize(ent, exact, SHOTS)
        print(f"[{label} Aer]\n{table(results[label], label)}", flush=True)
    d = outdir(backend_name)
    two_q = {n: int(np.mean([sum(1 for i in c.data if len(i.qubits) == 2)
                             for (m, _, _), c in zip(meta, tcircs) if m == n])) for n in SIZES}
    (d / "rehearsal.json").write_text(json.dumps({
        "backend": backend_name, "when": datetime.now(UTC).isoformat(timespec="seconds"),
        "circuits": len(tcircs), "estimate_seconds": est, "mean_two_qubit_gates": two_q,
        "aer": results}, indent=1))


def run_hardware(backend_name: str, budget: float, reserve: float) -> None:
    from qiskit_aer import AerSimulator

    from qwb.qpu import BudgetGuard, account_usage_seconds, capped_sampler, estimate_sampler_seconds

    backend, svc = get_backend(backend_name)
    if svc is None:
        raise SystemExit("run needs a live backend")
    meta, circs, _exact = logical_circuits()
    tcircs = transpile_all(circs, backend.target)
    est = estimate_sampler_seconds(tcircs, SHOTS, backend)
    guard = BudgetGuard(budget_seconds=budget, reserve_seconds=reserve, max_job_seconds=60.0,
                        account_usage=lambda: account_usage_seconds(svc))
    usage = svc.usage()
    status = backend.status()
    print(f"IBM allowance: used {usage.get('usage_consumed_seconds')}s, remaining "
          f"{usage.get('usage_remaining_seconds')}s; guard remaining {guard.remaining():.1f}s; estimate {est:.1f}s; "
          f"{backend_name} operational={status.operational} pending={status.pending_jobs}", flush=True)
    # The noisy simulation uses the calibration current at submission time.
    sim = AerSimulator.from_backend(backend).run(tcircs, shots=SHOTS, seed_simulator=7).result()
    sim_counts = [sim.get_counts(i) for i in range(len(tcircs))]

    def submit(max_execution_time: int):
        job = capped_sampler(backend, max_execution_time).run(tcircs, shots=SHOTS)
        print(f"submitted E9 repeats job {job.job_id()} ({len(tcircs)} circuits, cap {max_execution_time}s)", flush=True)
        return job

    qr = guard.run(experiment="e09", run=f"repeats-4-6-8q-{backend_name}", estimate_seconds=est,
                   submit=submit, backend=backend_name)
    counts = [pub.data.meas.get_counts() for pub in qr.result]
    d = outdir(backend_name)
    (d / "hardware-raw.json").write_text(json.dumps({
        "backend": backend_name, "job_id": qr.job_id, "qpu_seconds": qr.qpu_seconds, "cap_seconds": qr.cap_seconds,
        "estimate_seconds": est, "finished": datetime.now(UTC).isoformat(timespec="seconds"), "shots": SHOTS,
        "meta": meta, "counts": counts, "noisy_sim_counts": sim_counts}))
    print(f"job {qr.job_id} used {qr.qpu_seconds:.2f}s (estimate {est:.1f}s)", flush=True)
    analyze(backend_name)


def analyze(backend_name: str) -> None:
    d = outdir(backend_name)
    raw = json.loads((d / "hardware-raw.json").read_text())
    meta = [tuple(m) for m in raw["meta"]]
    _, _, exact = logical_circuits()
    hw = summarize(entries_from_counts(meta, raw["counts"]), exact, raw["shots"])
    sim = summarize(entries_from_counts(meta, raw["noisy_sim_counts"]), exact, raw["shots"])
    (d / "hardware-summary.json").write_text(json.dumps({
        "backend": backend_name, "job_id": raw["job_id"], "qpu_seconds": raw["qpu_seconds"],
        "hardware": hw, "noisy_sim_at_submission": sim}, indent=1))
    print(table(hw, "QPU"))
    print(table(sim, "noisy sim"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("rehearse", "run", "analyze"))
    ap.add_argument("--backend", required=True)
    ap.add_argument("--budget", type=float, default=240.0)
    ap.add_argument("--reserve", type=float, default=15.0)
    args = ap.parse_args()
    if args.step == "rehearse":
        rehearse(args.backend)
    elif args.step == "run":
        run_hardware(args.backend, args.budget, args.reserve)
    else:
        analyze(args.backend)


if __name__ == "__main__":
    main()
