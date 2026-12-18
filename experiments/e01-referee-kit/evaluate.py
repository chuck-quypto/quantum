"""Referee for E1 candidates.

    python evaluate.py candidates/adder_cuccaro.py --task adder

The candidate is imported in a subprocess and built at every size the task lists. The
subprocess only hands back each circuit's gate list. This process, which never imports the
candidate, rebuilds the circuits from those gate lists and checks them: on every input for
the exhaustive sizes and on 262,144 random inputs for the larger ones. So a candidate cannot
report its own cost or patch the checker (code review finding H2, 15 December 2026).

The score is Toffoli count times qubit count, summed over the task's reporting sizes; a single
wrong answer or dirty ancilla at any size makes the candidate incorrect.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

OPS = {"x": 1, "cx": 2, "ccx": 3, "and": 3, "unand": 3}
METHOD = {"x": "x", "cx": "cx", "ccx": "ccx", "and": "and_compute", "unand": "and_uncompute"}


def load_tasks():
    """E1's tasks.py, loaded under its own name so it cannot clash with another experiment's tasks module."""
    import importlib.util

    if "e01_tasks" not in sys.modules:
        spec = importlib.util.spec_from_file_location("e01_tasks", HERE / "tasks.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["e01_tasks"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["e01_tasks"]


def evaluate(candidate, args: dict) -> dict:
    """Called inside the sandbox subprocess: build the circuits and return their gate lists only."""
    out = {}
    for n in args["sizes"]:
        circ = candidate.build(n)
        out[str(n)] = {"n_qubits": int(circ.n_qubits), "ops": [[str(op[0]), *[int(q) for q in op[1:]]] for op in circ.ops]}
    return out


def rebuild(raw: dict):
    """Turn a gate list from the subprocess into a fresh ReversibleCircuit, checking every field."""
    from qwb.referees.reversible import ReversibleCircuit

    n_qubits = raw["n_qubits"]
    if type(n_qubits) is not int or not 0 < n_qubits <= 100_000:
        raise ValueError("bad qubit count")
    c = ReversibleCircuit(n_qubits)
    for op in raw["ops"]:
        name, qs = op[0], op[1:]
        if name not in OPS or len(qs) != OPS[name] or any(type(q) is not int for q in qs):
            raise ValueError(f"bad gate {op!r}")
        getattr(c, METHOD[name])(*qs)
    return c


def score_circuits(raw: dict, task: str) -> dict:
    """Check and cost rebuilt circuits in this (trusted) process."""
    sys.path.insert(0, str(REPO))
    from qwb.referees.reversible import verify

    tasks = load_tasks()
    exhaustive, sampled, report = tasks.SIZES[task]
    rows = []
    for n in exhaustive + sampled:
        if str(n) not in raw:
            return {"correct": False, "reason": f"no circuit for n={n}"}
        try:
            circ = rebuild(raw[str(n)])
        except (ValueError, TypeError, KeyError) as e:
            return {"correct": False, "reason": f"n={n}: {e}"}
        spec = tasks.TASKS[task](n)
        need = 1 + max(q for r in spec.inputs + spec.outputs for q in r.qubits)
        if circ.n_qubits < need:
            return {"correct": False, "reason": f"n={n}: circuit has {circ.n_qubits} qubits, the registers need {need}"}
        res = verify(circ, spec)
        if not res["correct"]:
            return {"correct": False, "reason": f"n={n}: {res['counterexample']}"}
        if n in exhaustive and not res["exhaustive"]:
            return {"correct": False, "reason": f"n={n} was meant to be checked on every input"}
        rows.append({"n": n, "exhaustive": res["exhaustive"], "tested": res["tested"], **circ.cost()})
    by_n = {r["n"]: r for r in rows}
    return {
        "correct": True,
        "rows": rows,
        "toffoli": {str(n): by_n[n]["toffoli"] for n in report},
        "qubits": {str(n): by_n[n]["qubits"] for n in report},
        # Headline scalar used by the search loop: lower is better.
        "score": sum(by_n[n]["toffoli"] * by_n[n]["qubits"] for n in report),
    }


def referee(candidate_path: str | Path, task: str, timeout: float = 120.0) -> dict:
    sys.path.insert(0, str(REPO))
    from qwb.sandbox import run_candidate

    tasks = load_tasks()
    exhaustive, sampled, _ = tasks.SIZES[task]
    r = run_candidate(Path(candidate_path).resolve(), Path(__file__).resolve(),
                      {"sizes": exhaustive + sampled}, timeout=timeout)
    if not r.ok:
        return {"correct": False, "reason": r.error, "seconds": r.seconds}
    if not isinstance(r.value, dict):
        return {"correct": False, "reason": "candidate returned no circuits", "seconds": r.seconds}
    return {**score_circuits(r.value, task), "seconds": round(r.seconds, 3)}


if __name__ == "__main__":
    tasks = load_tasks()
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("--task", required=True, choices=list(tasks.TASKS))
    a = ap.parse_args()
    print(json.dumps(referee(a.candidate, a.task), indent=2))
