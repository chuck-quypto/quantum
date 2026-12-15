"""E9: Watching a quantum kernel collapse, on a simulator and on a real IBM QPU.

Part A (simulator, 0 QPU s): ZZFeatureMap fidelity kernel variance and SVM accuracy across
n = 2..16 qubits on binary digits (0 vs 1, PCA-projected), compared with a no-entanglement
product-state kernel ablation and a tuned classical RBF SVM.

Part B (real IBM Heron QPU via BudgetGuard): 8x8 off-diagonal kernel matrices at n = 4 and
n = 6 qubits (56 circuits batched into 1 SamplerV2 job, shots=1024), compared against
noiseless Statevector and noisy FakeTorino simulation.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from qiskit import QuantumCircuit
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeTorino
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from qwb.ledger import Entry, Ledger
from qwb.qpu import BudgetGuard, account_usage_seconds, capped_sampler, estimate_sampler_seconds

ROOT = Path(__file__).resolve().parents[2]


def feature_circuit(x: np.ndarray, *, entangle: bool = True) -> QuantumCircuit:
    n = len(x)
    if entangle:
        return zz_feature_map(n, reps=2, entanglement="linear").assign_parameters(x).decompose()
    qc = QuantumCircuit(n)
    for _ in range(2):
        for i in range(n):
            qc.h(i)
            qc.rz(2.0 * float(x[i]), i)
    return qc


def exact_kernel_matrix(X: np.ndarray, *, entangle: bool = True) -> np.ndarray:
    states = np.stack([Statevector.from_instruction(feature_circuit(x, entangle=entangle)).data for x in X])
    overlaps = np.abs(states @ states.conj().T) ** 2
    return np.clip(overlaps.real, 0.0, 1.0)


def overlap_circuit(xi: np.ndarray, xj: np.ndarray) -> QuantumCircuit:
    ui = feature_circuit(xi, entangle=True)
    uj = feature_circuit(xj, entangle=True)
    qc = ui.compose(uj.inverse())
    qc.measure_all()
    return qc


def offdiag_stats(K: np.ndarray) -> dict[str, float]:
    iu = np.triu_indices(len(K), k=1)
    vals = K[iu]
    return {"mean": round(float(vals.mean()), 6), "std": round(float(vals.std()), 6), "var": round(float(vals.var()), 8)}


def run_simulator_sweep() -> list[dict]:
    digits = load_digits()
    mask = (digits.target == 0) | (digits.target == 1)
    X_raw, y_raw = digits.data[mask], digits.target[mask]
    rng = np.random.default_rng(42)
    idx = rng.choice(len(y_raw), size=60, replace=False)
    X_sub, y_sub = X_raw[idx], y_raw[idx]

    rows = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for n in (2, 4, 6, 8, 10, 12, 14):
        X_pca = PCA(n_components=n, random_state=42).fit_transform(X_sub)
        X_scaled = MinMaxScaler((0, np.pi)).fit_transform(X_pca)

        K_q = exact_kernel_matrix(X_scaled, entangle=True)
        K_noent = exact_kernel_matrix(X_scaled, entangle=False)

        q_acc = float(cross_val_score(SVC(kernel="precomputed", C=1.0), K_q, y_sub, cv=cv).mean())
        noent_acc = float(cross_val_score(SVC(kernel="precomputed", C=1.0), K_noent, y_sub, cv=cv).mean())
        rbf_acc = float(
            max(cross_val_score(SVC(kernel="rbf", C=c), X_scaled, y_sub, cv=cv).mean() for c in (0.1, 1.0, 10.0))
        )
        row = {
            "qubits": n,
            "quantum_offdiag": offdiag_stats(K_q),
            "no_entangle_offdiag": offdiag_stats(K_noent),
            "cv5_quantum_svm": round(q_acc, 4),
            "cv5_no_entangle_svm": round(noent_acc, 4),
            "cv5_classical_rbf_svm": round(rbf_acc, 4),
        }
        rows.append(row)
        print(
            f"[sim n={n:2d}] var_q={row['quantum_offdiag']['var']:.6f} var_noent={row['no_entangle_offdiag']['var']:.6f} "
            f"| acc q={q_acc:.3f} noent={noent_acc:.3f} rbf={rbf_acc:.3f}",
            flush=True,
        )
    return rows


def run_hardware_check(backend_name: str, *, shots: int = 1024) -> dict:
    load_dotenv()
    digits = load_digits()
    mask = (digits.target == 0) | (digits.target == 1)
    X_raw = digits.data[mask]
    rng = np.random.default_rng(7)
    X8_raw = X_raw[rng.choice(len(X_raw), size=8, replace=False)]

    pairs = [(i, j) for i in range(8) for j in range(i + 1, 8)]
    circuits_meta: list[tuple[int, int, int, QuantumCircuit]] = []
    exact_mats: dict[int, np.ndarray] = {}

    for n in (4, 6):
        X_scaled = MinMaxScaler((0, np.pi)).fit_transform(PCA(n_components=n, random_state=7).fit_transform(X8_raw))
        exact_mats[n] = exact_kernel_matrix(X_scaled, entangle=True)
        for i, j in pairs:
            circuits_meta.append((n, i, j, overlap_circuit(X_scaled[i], X_scaled[j])))

    # Rehearse on noisy FakeTorino simulator first (0 QPU seconds)
    fake = FakeTorino()
    sim = AerSimulator.from_backend(fake)
    pm_sim = generate_preset_pass_manager(optimization_level=3, backend=fake)
    sim_circs = pm_sim.run([c for _, _, _, c in circuits_meta])
    sim_counts = sim.run(sim_circs, shots=shots, seed_simulator=42).result().get_counts()

    noisy_mats = {4: np.eye(8), 6: np.eye(8)}
    for (n, i, j, _), counts in zip(circuits_meta, sim_counts):
        p0 = counts.get("0" * n, 0) / shots
        noisy_mats[n][i, j] = noisy_mats[n][j, i] = p0

    # Live IBM Heron QPU behind BudgetGuard
    svc = QiskitRuntimeService(
        channel="ibm_quantum_platform",
        token=os.environ["QISKIT_IBM_TOKEN"],
        instance=os.environ.get("QISKIT_IBM_INSTANCE") or None,
    )
    backend = svc.backend(backend_name)
    pm_qpu = generate_preset_pass_manager(optimization_level=3, backend=backend)
    qpu_circs = pm_qpu.run([c for _, _, _, c in circuits_meta])

    guard = BudgetGuard(budget_seconds=240.0, reserve_seconds=60.0, max_job_seconds=60.0,
                        account_usage=lambda: account_usage_seconds(svc))
    estimate = estimate_sampler_seconds(qpu_circs, shots, backend)

    def _submit(max_execution_time: int):
        job = capped_sampler(backend, max_execution_time).run(qpu_circs, shots=shots)
        print(f"submitted E9 job {job.job_id()} to {backend.name} ({len(qpu_circs)} circuits, {shots} shots, "
              f"estimate {estimate:.1f}s, cap {max_execution_time}s)", flush=True)
        return job

    qpu_run = guard.run(
        experiment="e09",
        run=f"kernel-4q-6q-{backend.name}",
        estimate_seconds=estimate,
        submit=_submit,
        backend=backend.name,
    )
    job_id, pub_results = qpu_run.job_id, qpu_run.result
    print(f"E9 job {job_id} used {qpu_run.qpu_seconds:.2f} QPU seconds (measured by IBM)", flush=True)

    qpu_mats = {4: np.eye(8), 6: np.eye(8)}
    for (n, i, j, _), pub in zip(circuits_meta, pub_results):
        counts = pub.data.meas.get_counts()
        p0 = counts.get("0" * n, 0) / shots
        qpu_mats[n][i, j] = qpu_mats[n][j, i] = p0

    hw_summary = {"backend": backend.name, "job_id": job_id, "shots": shots,
                  "qpu_seconds_measured": qpu_run.qpu_seconds, "sizes": {}}
    for n in (4, 6):
        ex, ns, qp = exact_mats[n], noisy_mats[n], qpu_mats[n]
        hw_summary["sizes"][str(n)] = {
            "exact_offdiag": offdiag_stats(ex),
            "noisy_sim_offdiag": offdiag_stats(ns),
            "qpu_offdiag": offdiag_stats(qp),
            "qpu_vs_exact_mae": round(float(np.abs(qp - ex)[np.triu_indices(8, k=1)].mean()), 5),
            "noisy_vs_exact_mae": round(float(np.abs(ns - ex)[np.triu_indices(8, k=1)].mean()), 5),
        }
        print(f"[QPU {backend.name} n={n}] {hw_summary['sizes'][str(n)]}", flush=True)
    return hw_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, help="Operational IBM QPU name (e.g. ibm_kingston)")
    ap.add_argument("--shots", type=int, default=1024)
    args = ap.parse_args()

    t0 = time.perf_counter()
    sim_rows = run_simulator_sweep()
    hw = run_hardware_check(args.backend, shots=args.shots)
    wall = round(time.perf_counter() - t0, 1)

    out = ROOT / "results" / "e09" / "kernel-collapse.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"simulator_sweep": sim_rows, "hardware": hw, "wall_seconds": wall}
    out.write_text(json.dumps(payload, indent=1))
    Ledger().add(Entry(experiment="e09", run="kernel-collapse-sim", model="statevector+FakeTorino", wall_seconds=wall))
    print(f"wrote {out.relative_to(ROOT)} in {wall:.1f}s", flush=True)


if __name__ == "__main__":
    main()
