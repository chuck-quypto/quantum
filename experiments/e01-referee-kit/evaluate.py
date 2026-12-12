"""Referee for E1 candidates.

    python evaluate.py candidates/adder_cuccaro.py --task adder

The candidate is imported in a subprocess, built at several sizes, and checked on
every input for n <= 8 (up to 65,536 inputs) and on 262,144 random inputs for larger
n. The score is the Toffoli count and qubit count at the reporting sizes; a single
wrong answer or dirty ancilla at any size scores zero.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def evaluate(candidate, args: dict) -> dict:
    """Called inside the sandbox subprocess."""
    sys.path.insert(0, args["repo"])
    sys.path.insert(0, args["here"])
    import tasks
    from qwb.referees.reversible import ReversibleCircuit, verify

    spec_fn = tasks.TASKS[args["task"]]
    rows = []
    for n in tasks.SIZES_EXHAUSTIVE + tasks.SIZES_SAMPLED:
        circ = candidate.build(n)
        if not isinstance(circ, ReversibleCircuit):
            return {"correct": False, "reason": f"build({n}) did not return a ReversibleCircuit"}
        res = verify(circ, spec_fn(n))
        if not res["correct"]:
            return {"correct": False, "reason": f"n={n}: {res['counterexample']}"}
        rows.append({"n": n, "exhaustive": res["exhaustive"], "tested": res["tested"], **circ.cost()})
    by_n = {r["n"]: r for r in rows}
    return {
        "correct": True,
        "rows": rows,
        "toffoli": {str(n): by_n[n]["toffoli"] for n in tasks.REPORT_AT},
        "qubits": {str(n): by_n[n]["qubits"] for n in tasks.REPORT_AT},
        # Headline scalar used by the search loop: lower is better.
        "score": sum(by_n[n]["toffoli"] * by_n[n]["qubits"] for n in tasks.REPORT_AT),
    }


def referee(candidate_path: str | Path, task: str, timeout: float = 120.0) -> dict:
    sys.path.insert(0, str(HERE.parents[1]))
    from qwb.sandbox import run_candidate

    r = run_candidate(Path(candidate_path).resolve(), Path(__file__).resolve(),
                      {"task": task, "repo": str(HERE.parents[1]), "here": str(HERE)}, timeout=timeout)
    if not r.ok:
        return {"correct": False, "reason": r.error, "seconds": r.seconds}
    return {**r.value, "seconds": round(r.seconds, 3)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("--task", required=True, choices=["adder", "comparator", "popcount"])
    a = ap.parse_args()
    print(json.dumps(referee(a.candidate, a.task), indent=2))
