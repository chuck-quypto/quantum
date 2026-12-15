"""E11: An agent, ten QPU minutes, and a target (12-qubit GHZ state on real IBM Heron hardware).

Compares 3 compilation/mitigation strategies for a 12-qubit GHZ state:
  1. linear_opt0: linear CX chain, optimization_level=0
  2. tree_opt3:   log-depth CX tree, optimization_level=3
  3. tree_opt3_dd: log-depth CX tree, optimization_level=3 + XY4 dynamical decoupling

Each strategy runs Z-basis (for P(0^12) + P(1^12)) and X-basis (via H^12 for parity
coherence <X^12>), yielding GHZ fidelity witness F = 0.5 * (P0 + P1 + <X^12>).
F > 0.5 certifies genuine 12-qubit multipartite entanglement on real hardware.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeTorino

from qwb.qpu import BudgetGuard, account_usage_seconds, capped_sampler, estimate_sampler_seconds

ROOT = Path(__file__).resolve().parents[2]


def ghz_linear(n: int, *, x_basis: bool = False) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    if x_basis:
        qc.h(range(n))
    qc.measure_all()
    return qc


def ghz_tree(n: int, *, x_basis: bool = False) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    qc.h(0)
    active = [0]
    nxt = 1
    while nxt < n:
        new_active = []
        for q in active:
            if nxt < n:
                qc.cx(q, nxt)
                new_active.append(nxt)
                nxt += 1
        active.extend(new_active)
    if x_basis:
        qc.h(range(n))
    qc.measure_all()
    return qc


def ghz_metrics(z_counts: dict[str, int], x_counts: dict[str, int], n: int) -> dict[str, float]:
    z_tot = sum(z_counts.values())
    x_tot = sum(x_counts.values())
    p0 = z_counts.get("0" * n, 0) / z_tot
    p1 = z_counts.get("1" * n, 0) / z_tot
    pop = p0 + p1
    # Parity expectation <X^n>: +1 for even number of 1s, -1 for odd
    parity = sum((1 if bs.count("1") % 2 == 0 else -1) * c for bs, c in x_counts.items()) / x_tot
    fidelity = 0.5 * (pop + parity)
    return {
        "p_all_zero": round(p0, 5),
        "p_all_one": round(p1, 5),
        "population": round(pop, 5),
        "x_parity": round(parity, 5),
        "ghz_fidelity": round(fidelity, 5),
        "entangled_gt_0_5": bool(fidelity > 0.5),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, help="Operational IBM QPU name")
    ap.add_argument("--qubits", type=int, default=12)
    ap.add_argument("--shots", type=int, default=4096)
    args = ap.parse_args()

    load_dotenv()
    t0 = time.perf_counter()
    n = args.qubits

    raw_circs = {
        "linear_opt0": (ghz_linear(n, x_basis=False), ghz_linear(n, x_basis=True), 0),
        "tree_opt3": (ghz_tree(n, x_basis=False), ghz_tree(n, x_basis=True), 3),
        "tree_opt3_dd": (ghz_tree(n, x_basis=False), ghz_tree(n, x_basis=True), 3),
    }

    # 1. Rehearse on noisy FakeTorino simulator (0 QPU seconds)
    fake = FakeTorino()
    sim = AerSimulator.from_backend(fake)
    sim_results = {}
    for name in ("linear_opt0", "tree_opt3"):
        cz, cx, lvl = raw_circs[name]
        pm = generate_preset_pass_manager(optimization_level=lvl, backend=fake)
        tz, tx = pm.run([cz, cx])
        res = sim.run([tz, tx], shots=args.shots, seed_simulator=42).result().get_counts()
        sim_results[name] = {
            **ghz_metrics(res[0], res[1], n),
            "depth_z": int(tz.depth()),
            "two_q_z": sum(int(tz.count_ops().get(g, 0)) for g in ("cz", "cx", "ecr")),
        }
        print(f"[FakeTorino sim] {name:14s} F={sim_results[name]['ghz_fidelity']:.4f} depth={sim_results[name]['depth_z']}", flush=True)

    # 2. Run on live IBM Heron QPU behind BudgetGuard
    svc = QiskitRuntimeService(
        channel="ibm_quantum_platform",
        token=os.environ["QISKIT_IBM_TOKEN"],
        instance=os.environ.get("QISKIT_IBM_INSTANCE") or None,
    )
    backend = svc.backend(args.backend)
    pm0 = generate_preset_pass_manager(optimization_level=0, backend=backend)
    pm3 = generate_preset_pass_manager(optimization_level=3, backend=backend)

    t_lin_z, t_lin_x = pm0.run([raw_circs["linear_opt0"][0], raw_circs["linear_opt0"][1]])
    t_tree_z, t_tree_x = pm3.run([raw_circs["tree_opt3"][0], raw_circs["tree_opt3"][1]])

    guard = BudgetGuard(budget_seconds=240.0, reserve_seconds=60.0, max_job_seconds=60.0,
                        account_usage=lambda: account_usage_seconds(svc))
    plain_circs = [t_lin_z, t_lin_x, t_tree_z, t_tree_x]
    dd_circs = [t_tree_z, t_tree_x]
    plain_est = estimate_sampler_seconds(plain_circs, args.shots, backend)
    # DD inserts pulses into idle windows; the scheduled duration does not grow, so the same estimate holds.
    dd_est = estimate_sampler_seconds(dd_circs, args.shots, backend)

    def _submit_plain(max_execution_time: int):
        job = capped_sampler(backend, max_execution_time).run(plain_circs, shots=args.shots)
        print(f"submitted E11 plain job {job.job_id()} to {backend.name} (estimate {plain_est:.1f}s, cap {max_execution_time}s)", flush=True)
        return job

    plain = guard.run(
        experiment="e11",
        run=f"ghz{n}-plain-{backend.name}",
        estimate_seconds=plain_est,
        submit=_submit_plain,
        backend=backend.name,
    )
    job1_id, res1 = plain.job_id, plain.result

    def _submit_dd(max_execution_time: int):
        sampler = capped_sampler(backend, max_execution_time, **{
            "dynamical_decoupling.enable": True,
            "dynamical_decoupling.sequence_type": "XY4",
        })
        job = sampler.run(dd_circs, shots=args.shots)
        print(f"submitted E11 DD job {job.job_id()} to {backend.name} (estimate {dd_est:.1f}s, cap {max_execution_time}s)", flush=True)
        return job

    dd = guard.run(
        experiment="e11",
        run=f"ghz{n}-dd-{backend.name}",
        estimate_seconds=dd_est,
        submit=_submit_dd,
        backend=backend.name,
    )
    job2_id, res2 = dd.job_id, dd.result
    print(f"E11 measured usage: plain {plain.qpu_seconds:.2f}s, DD {dd.qpu_seconds:.2f}s", flush=True)

    def _two_q(qc: QuantumCircuit) -> int:
        return sum(int(qc.count_ops().get(g, 0)) for g in ("cz", "cx", "ecr"))

    qpu_results = {
        "linear_opt0": {
            **ghz_metrics(res1[0].data.meas.get_counts(), res1[1].data.meas.get_counts(), n),
            "depth_z": int(t_lin_z.depth()),
            "two_q_z": _two_q(t_lin_z),
            "job_id": job1_id,
        },
        "tree_opt3": {
            **ghz_metrics(res1[2].data.meas.get_counts(), res1[3].data.meas.get_counts(), n),
            "depth_z": int(t_tree_z.depth()),
            "two_q_z": _two_q(t_tree_z),
            "job_id": job1_id,
        },
        "tree_opt3_dd": {
            **ghz_metrics(res2[0].data.meas.get_counts(), res2[1].data.meas.get_counts(), n),
            "depth_z": int(t_tree_z.depth()),
            "two_q_z": _two_q(t_tree_z),
            "job_id": job2_id,
        },
    }
    for k, v in qpu_results.items():
        print(f"[QPU {backend.name}] {k:14s} F={v['ghz_fidelity']:.4f} pop={v['population']:.4f} X={v['x_parity']:.4f} depth={v['depth_z']} 2q={v['two_q_z']}", flush=True)

    wall = round(time.perf_counter() - t0, 1)
    out = ROOT / "results" / "e11" / f"ghz{n}-hardware.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "backend": backend.name,
        "qubits": n,
        "shots": args.shots,
        "noisy_sim_FakeTorino": sim_results,
        "qpu": qpu_results,
        "qpu_seconds_measured": {"plain": plain.qpu_seconds, "dd": dd.qpu_seconds},
        "wall_seconds": wall,
    }
    out.write_text(json.dumps(payload, indent=1))
    print(f"wrote {out.relative_to(ROOT)} in {wall:.1f}s", flush=True)


if __name__ == "__main__":
    main()
