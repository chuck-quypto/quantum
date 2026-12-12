"""E12: Benchmarking IBM's local AI transpiler against Qiskit standard optimization levels.

Measures two-qubit gate count, circuit depth, total gate count, and wall-clock transpile
time together on a diverse circuit suite targeting a 133-qubit IBM Heron topology (FakeTorino).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFT, EfficientSU2, QuantumVolume, ZZFeatureMap
from qiskit.quantum_info import random_clifford
from qiskit_ibm_runtime.fake_provider import FakeTorino
from qiskit_ibm_transpiler import generate_ai_pass_manager
from scipy import stats as sp_stats

from qwb.ledger import Entry, Ledger

ROOT = Path(__file__).resolve().parents[2]


def build_suite(seeds: list[int]) -> list[tuple[str, int, int, QuantumCircuit]]:
    suite: list[tuple[str, int, int, QuantumCircuit]] = []
    for seed in seeds:
        for n in (10, 20, 30):
            # 1. QFT
            qc = QFT(n).decompose()
            suite.append(("qft", n, seed, qc))
            # 2. Quantum Volume
            qv = QuantumVolume(n, depth=n, seed=seed).decompose()
            suite.append(("quantum_volume", n, seed, qv))
            # 3. EfficientSU2 (linear + full entanglement)
            su2 = EfficientSU2(n, reps=2, entanglement="circular").decompose()
            rng = np.random.default_rng(seed + n)
            su2 = su2.assign_parameters(rng.uniform(-np.pi, np.pi, su2.num_parameters))
            suite.append(("efficient_su2", n, seed, su2))
            # 4. ZZFeatureMap
            zz = ZZFeatureMap(n, reps=2, entanglement="linear").decompose()
            zz = zz.assign_parameters(rng.uniform(-np.pi, np.pi, zz.num_parameters))
            suite.append(("zz_feature_map", n, seed, zz))
        for n in (10, 20):
            # 5. Random Clifford
            cliff = random_clifford(n, seed=seed).to_circuit().decompose()
            suite.append(("random_clifford", n, seed, cliff))
    return suite


def circuit_metrics(qc: QuantumCircuit) -> dict[str, int]:
    ops = qc.count_ops()
    two_q = sum(int(ops.get(g, 0)) for g in ("cz", "cx", "ecr", "swap", "rzz", "iswap"))
    total = int(sum(int(v) for v in ops.values()))
    return {"two_qubit_gates": two_q, "depth": int(qc.depth()), "total_gates": total}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    t_start = time.perf_counter()
    backend = FakeTorino()
    suite = build_suite(list(range(args.seeds)))
    ai_pm = generate_ai_pass_manager(
        optimization_level=3,
        ai_optimization_level=3,
        coupling_map=backend.coupling_map,
        ai_layout_mode="keep",
        include_ai_synthesis=True,
    )

    rows = []
    for family, n, seed, qc in suite:
        rec = {"family": family, "qubits": n, "seed": seed, "methods": {}}
        for lvl in (1, 2, 3):
            t0 = time.perf_counter()
            out_qc = transpile(qc, backend=backend, optimization_level=lvl, seed_transpiler=seed)
            dt = round(time.perf_counter() - t0, 3)
            rec["methods"][f"qiskit_opt{lvl}"] = {**circuit_metrics(out_qc), "wall_seconds": dt}

        t0 = time.perf_counter()
        ai_qc = ai_pm.run(qc)
        dt = round(time.perf_counter() - t0, 3)
        rec["methods"]["ibm_local_ai_opt3"] = {**circuit_metrics(ai_qc), "wall_seconds": dt}
        rows.append(rec)
        q3 = rec["methods"]["qiskit_opt3"]
        ai = rec["methods"]["ibm_local_ai_opt3"]
        print(
            f"{family:16s} n={n:2d} s={seed} | qiskit_opt3: 2q={q3['two_qubit_gates']:4d} d={q3['depth']:4d} ({q3['wall_seconds']:.2f}s) "
            f"| ibm_ai: 2q={ai['two_qubit_gates']:4d} d={ai['depth']:4d} ({ai['wall_seconds']:.2f}s)",
            flush=True,
        )

    methods = ("qiskit_opt1", "qiskit_opt2", "qiskit_opt3", "ibm_local_ai_opt3")
    summary = {}
    for m in methods:
        two_q = [r["methods"][m]["two_qubit_gates"] for r in rows]
        depth = [r["methods"][m]["depth"] for r in rows]
        secs = [r["methods"][m]["wall_seconds"] for r in rows]
        summary[m] = {
            "mean_2q": round(float(np.mean(two_q)), 2),
            "median_2q": round(float(np.median(two_q)), 2),
            "mean_depth": round(float(np.mean(depth)), 2),
            "median_depth": round(float(np.median(depth)), 2),
            "mean_seconds": round(float(np.mean(secs)), 3),
            "total_seconds": round(float(np.sum(secs)), 2),
        }

    # Paired Wilcoxon tests: ibm_local_ai_opt3 vs qiskit_opt3
    ai_2q = np.array([r["methods"]["ibm_local_ai_opt3"]["two_qubit_gates"] for r in rows])
    q3_2q = np.array([r["methods"]["qiskit_opt3"]["two_qubit_gates"] for r in rows])
    ai_d = np.array([r["methods"]["ibm_local_ai_opt3"]["depth"] for r in rows])
    q3_d = np.array([r["methods"]["qiskit_opt3"]["depth"] for r in rows])
    paired = {
        "ai_vs_qiskit3_2q_ratio_median": round(float(np.median(ai_2q / np.maximum(q3_2q, 1))), 4),
        "ai_vs_qiskit3_2q_wilcoxon_p": float(sp_stats.wilcoxon(ai_2q - q3_2q).pvalue),
        "ai_vs_qiskit3_depth_ratio_median": round(float(np.median(ai_d / np.maximum(q3_d, 1))), 4),
        "ai_vs_qiskit3_depth_wilcoxon_p": float(sp_stats.wilcoxon(ai_d - q3_d).pvalue),
        "ai_wins_2q": int((ai_2q < q3_2q).sum()),
        "qiskit3_wins_2q": int((q3_2q < ai_2q).sum()),
        "ties_2q": int((ai_2q == q3_2q).sum()),
    }

    wall = round(time.perf_counter() - t_start, 1)
    out = ROOT / "results" / "e12" / "transpiler-bench.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "backend": "FakeTorino (133Q Heron)",
        "circuits": len(rows),
        "summary": summary,
        "paired_ai_vs_qiskit3": paired,
        "rows": rows,
        "wall_seconds": wall,
    }
    out.write_text(json.dumps(payload, indent=1))
    Ledger().add(
        Entry(
            experiment="e12",
            run="transpiler-bench",
            model="qiskit-opt123-vs-ibm-local-ai",
            wall_seconds=wall,
            note=f"FakeTorino circuits={len(rows)}",
        )
    )
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)
    print("PAIRED:", json.dumps(paired, indent=2), flush=True)
    print(f"wrote {out.relative_to(ROOT)} in {wall:.1f}s", flush=True)


if __name__ == "__main__":
    main()
