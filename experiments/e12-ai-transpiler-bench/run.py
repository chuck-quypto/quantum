"""E12 v2: IBM's local AI transpiler against Qiskit, counted in the same native gates.

Every method is given the full backend (``FakeTorino``, 133-qubit Heron), so every output is in
the device basis (cz, rz, sx, x). The referee (``referee.py``) then checks, for every output:

1. only native gates are present (the first run failed this on the AI side);
2. two-qubit gates are counted by arity, never by name;
3. Quantum Volume outputs are at or above the 3-per-SU(4)-block floor;
4. on a small suite (5 qubits, every family), each output is equivalent to its input after
   undoing the compiler's qubit permutations (layout-aware statevector check).

A Qiskit-only positive and negative control for the referee lives in ``test_referee.py``.

Instances: QFT, EfficientSU2 and ZZFeatureMap give one gate structure per size (seeds change only
angles or nothing), so each size is one instance and the seeds become compiler-seed repeats.
Quantum Volume and random Clifford give a new circuit per seed, so each seed is an instance.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import traceback
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import random_clifford
from qiskit_ibm_runtime.fake_provider import FakeTorino
from scipy import stats as sp_stats

warnings.filterwarnings("ignore", category=DeprecationWarning)
from qiskit.circuit.library import QFT, EfficientSU2, QuantumVolume, ZZFeatureMap

sys.path.insert(0, str(Path(__file__).resolve().parent))
import referee

ROOT = Path(__file__).resolve().parents[2]
FAMILIES_PER_SEED = {"quantum_volume", "random_clifford"}


def make_circuit(family: str, n: int, seed: int) -> QuantumCircuit:
    if family == "qft":
        return QFT(n).decompose()
    if family == "quantum_volume":
        return QuantumVolume(n, depth=n, seed=seed).decompose()
    rng = np.random.default_rng(seed + n)
    if family == "efficient_su2":
        c = EfficientSU2(n, reps=2, entanglement="circular").decompose()
        return c.assign_parameters(rng.uniform(-np.pi, np.pi, c.num_parameters))
    if family == "zz_feature_map":
        c = ZZFeatureMap(n, reps=2, entanglement="linear").decompose()
        return c.assign_parameters(rng.uniform(-np.pi, np.pi, c.num_parameters))
    if family == "random_clifford":
        return random_clifford(n, seed=seed).to_circuit().decompose()
    raise ValueError(family)


def build_suite(seeds: list[int], sizes: dict[str, tuple[int, ...]]):
    return [(f, n, s, make_circuit(f, n, s)) for s in seeds for f, ns in sizes.items() for n in ns]


MAIN_SIZES = {
    "qft": (10, 20, 30),
    "quantum_volume": (10, 20, 30),
    "efficient_su2": (10, 20, 30),
    "zz_feature_map": (10, 20, 30),
    "random_clifford": (10, 20),
}
SMALL_SIZES = {f: (5,) for f in MAIN_SIZES}


class Arms:
    """All compile methods. AI pass managers are built once per seed and warmed up before timing."""

    def __init__(self, backend, seeds: list[int], include_ai: bool):
        from qiskit.transpiler import generate_preset_pass_manager

        self.backend = backend
        self.pms: dict[str, dict[int, object]] = {}
        self.build_errors: dict[str, str] = {}
        for lvl in (1, 2, 3):
            self.pms[f"qiskit_opt{lvl}"] = {
                s: generate_preset_pass_manager(optimization_level=lvl, backend=backend, seed_transpiler=s)
                for s in seeds
            }
        self.pms["qiskit_opt3_trivial_layout"] = {
            s: generate_preset_pass_manager(
                optimization_level=3, backend=backend, seed_transpiler=s, layout_method="trivial"
            )
            for s in seeds
        }
        if include_ai:
            from qiskit_ibm_transpiler import generate_ai_pass_manager

            for name, mode in (("ai_opt3", "optimize"), ("ai_opt3_keep_layout", "keep")):
                try:
                    self.pms[name] = {
                        s: generate_ai_pass_manager(
                            optimization_level=3,
                            ai_optimization_level=3,
                            backend=backend,  # the fix: gives the AI pass manager the native basis
                            ai_layout_mode=mode,
                            include_ai_synthesis=True,
                            qiskit_transpile_options={"seed_transpiler": s},
                        )
                        for s in seeds
                    }
                except Exception as e:  # noqa: BLE001
                    self.build_errors[name] = f"{type(e).__name__}: {e}"

    def warm_up(self) -> dict[str, float]:
        qc = make_circuit("quantum_volume", 8, 99)
        out = {}
        for name, by_seed in self.pms.items():
            for pm in by_seed.values():
                t0 = time.perf_counter()
                try:
                    pm.run(qc)
                    out.setdefault(name, round(time.perf_counter() - t0, 3))
                except Exception as e:  # noqa: BLE001 - per-circuit errors are also recorded in the main loop
                    out[name] = f"{type(e).__name__}: {e}"
                    break
        return out

    def run(self, name: str, seed: int, qc: QuantumCircuit):
        t0 = time.perf_counter()
        out = self.pms[name][seed].run(qc)
        return out, round(time.perf_counter() - t0, 4)


def git_info() -> dict:
    def g(*a):
        return subprocess.run(["git", *a], check=False, cwd=ROOT, capture_output=True, text=True).stdout.strip()

    return {"git_commit": g("rev-parse", "HEAD"), "git_dirty": bool(g("status", "--porcelain"))}


def versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform(), "cpu_count": os.cpu_count()}
    for p in ("qiskit", "qiskit-ibm-runtime", "qiskit-ibm-transpiler", "torch", "numpy"):
        try:
            out[p] = version(p)
        except Exception:  # noqa: BLE001
            out[p] = None
    return out


def compile_all(arms: Arms, suite, check_equivalence: bool):
    rows, failures = [], []
    target = arms.backend.target
    for family, n, seed, qc in suite:
        rec = {"family": family, "qubits": n, "seed": seed, "methods": {}}
        floor = referee.qv_two_qubit_floor(qc) if family == "quantum_volume" else None
        if floor is not None:
            rec["qv_two_qubit_floor"] = floor
        for name in arms.pms:
            try:
                out, dt = arms.run(name, seed, qc)
            except Exception as e:  # noqa: BLE001
                rec["methods"][name] = {"error": f"{type(e).__name__}: {e}"}
                failures.append((family, n, seed, name, "compile error", f"{type(e).__name__}: {e}"))
                traceback.print_exc()
                continue
            m = {**referee.metrics(out), "wall_seconds": dt}
            bad = referee.native_violations(out, target)
            m["non_native"] = bad
            if bad:
                failures.append((family, n, seed, name, "non-native gates", bad))
            if floor is not None and m["two_qubit_gates"] < floor:
                failures.append((family, n, seed, name, "below QV floor", m["two_qubit_gates"]))
            if check_equivalence:
                try:
                    fid = referee.layout_aware_fidelity(qc, out, seed=seed)
                except ValueError as e:
                    fid = None
                    m["equivalence_skipped"] = str(e)
                m["equivalence_fidelity"] = fid
                if fid is not None and fid < 1 - 1e-6:
                    # Is it a wrong circuit, or right gates with a wrong reported layout?
                    found = referee.relabelled_equivalence(qc, out, seed=seed)
                    m["equivalent_under_other_layout"] = found
                    kind = "layout metadata wrong (gates correct)" if found else "not equivalent"
                    failures.append((family, n, seed, name, kind, fid))
            rec["methods"][name] = m
        rows.append(rec)
        line = " | ".join(
            f"{k}: 2q={v['two_qubit_gates']} d={v['depth']}" if "error" not in v else f"{k}: ERROR"
            for k, v in rec["methods"].items()
            if k in ("qiskit_opt3", "ai_opt3", "ai_opt3_keep_layout")
        )
        print(f"{family:16s} n={n:2d} s={seed} | {line}", flush=True)
    return rows, failures


def instances(rows, method: str, base: str, key: str):
    """Average over compiler seeds within an instance; return {(family, n, inst): (method, base)}."""
    acc: dict[tuple, list[tuple[float, float]]] = {}
    for r in rows:
        a, b = r["methods"].get(method, {}), r["methods"].get(base, {})
        if key not in a or key not in b:
            continue
        inst = r["seed"] if r["family"] in FAMILIES_PER_SEED else "all"
        acc.setdefault((r["family"], r["qubits"], inst), []).append((a[key], b[key]))
    return {k: (float(np.mean([x for x, _ in v])), float(np.mean([y for _, y in v]))) for k, v in acc.items()}


def paired(rows, method: str, base: str, key: str, boot: int = 10000) -> dict:
    inst = instances(rows, method, base, key)
    if not inst:
        return {"instances": 0}
    a = np.array([v[0] for v in inst.values()])
    b = np.array([v[1] for v in inst.values()])
    logr = np.log(np.maximum(a, 1) / np.maximum(b, 1))
    rng = np.random.default_rng(0)
    bs = rng.choice(logr, size=(boot, len(logr))).mean(axis=1)
    wins, losses = int((a < b).sum()), int((a > b).sum())
    fam = {}
    for f in sorted({k[0] for k in inst}):
        sel = [i for i, k in enumerate(inst) if k[0] == f]
        fam[f] = {
            "instances": len(sel),
            "geomean_ratio": round(float(np.exp(logr[sel].mean())), 4),
            "wins": int((a[sel] < b[sel]).sum()),
            "losses": int((a[sel] > b[sel]).sum()),
        }
    return {
        "instances": len(inst),
        "geomean_ratio": round(float(np.exp(logr.mean())), 4),
        "geomean_ratio_ci95": [round(float(np.exp(np.percentile(bs, 2.5))), 4),
                               round(float(np.exp(np.percentile(bs, 97.5))), 4)],
        "wins": wins,
        "losses": losses,
        "ties": len(inst) - wins - losses,
        "sign_test_p": float(sp_stats.binomtest(wins, wins + losses).pvalue) if wins + losses else None,
        "by_family": fam,
    }


def summarise(rows, methods):
    s = {}
    for m in methods:
        ok = [r["methods"][m] for r in rows if "error" not in r["methods"].get(m, {"error": 1})]
        if not ok:
            s[m] = {"circuits": 0}
            continue
        s[m] = {
            "circuits": len(ok),
            "mean_2q": round(float(np.mean([x["two_qubit_gates"] for x in ok])), 2),
            "mean_depth": round(float(np.mean([x["depth"] for x in ok])), 2),
            "mean_2q_depth": round(float(np.mean([x["two_qubit_depth"] for x in ok])), 2),
            "mean_seconds": round(float(np.mean([x["wall_seconds"] for x in ok])), 4),
            "median_seconds": round(float(np.median([x["wall_seconds"] for x in ok])), 4),
        }
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--no-ai", action="store_true", help="Qiskit arms only (for testing the harness)")
    ap.add_argument("--out", default="results/e12/transpiler-bench-v2.json")
    args = ap.parse_args()

    t_start = time.perf_counter()
    backend = FakeTorino()
    seeds = list(range(args.seeds))
    arms = Arms(backend, seeds, include_ai=not args.no_ai)
    if arms.build_errors:
        print("AI pass manager build errors:", arms.build_errors, flush=True)
    warm = arms.warm_up()
    print("warm-up seconds (first call, not counted):", warm, flush=True)

    print("== equivalence suite (5 qubits, every family, every method)", flush=True)
    small_rows, small_fail = compile_all(arms, build_suite(seeds, SMALL_SIZES), check_equivalence=True)
    print("== main suite", flush=True)
    rows, fail = compile_all(arms, build_suite(seeds, MAIN_SIZES), check_equivalence=False)

    methods = list(arms.pms)
    comparisons = {}
    for m in methods:
        if m == "qiskit_opt3":
            continue
        comparisons[f"{m}_vs_qiskit_opt3"] = {
            k: paired(rows, m, "qiskit_opt3", k) for k in ("two_qubit_gates", "depth", "two_qubit_depth")
        }
    if "ai_opt3_keep_layout" in methods:
        comparisons["ai_opt3_keep_layout_vs_qiskit_opt3_trivial_layout"] = {
            k: paired(rows, "ai_opt3_keep_layout", "qiskit_opt3_trivial_layout", k)
            for k in ("two_qubit_gates", "depth", "two_qubit_depth")
        }

    wall = round(time.perf_counter() - t_start, 1)
    all_fail = [list(map(str, f)) for f in small_fail + fail]
    payload = {
        "version": 2,
        "backend": "FakeTorino (133Q Heron), all methods given the full backend",
        "methods": methods,
        "ai_build_errors": arms.build_errors,
        "warm_up_seconds": warm,
        "referee_failures": all_fail,
        "summary": summarise(rows, methods),
        "comparisons": comparisons,
        "equivalence_rows": small_rows,
        "rows": rows,
        "provenance": {**git_info(), **versions(), "argv": sys.argv},
        "wall_seconds": wall,
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1))
    try:
        from qwb.ledger import Entry, Ledger

        Ledger().add(Entry(experiment="e12", run="transpiler-bench-v2", model="qiskit-vs-ibm-local-ai",
                           wall_seconds=wall, note=f"FakeTorino circuits={len(rows)} failures={len(all_fail)}"))
    except Exception as e:  # noqa: BLE001
        print("ledger write failed:", e, flush=True)
    print("SUMMARY:", json.dumps(payload["summary"], indent=1), flush=True)
    print("COMPARISONS:", json.dumps(comparisons, indent=1), flush=True)
    print(f"REFEREE FAILURES: {len(all_fail)}", flush=True)
    for f in all_fail[:50]:
        print("  ", f, flush=True)
    print(f"wrote {out} in {wall:.1f}s", flush=True)


if __name__ == "__main__":
    main()
