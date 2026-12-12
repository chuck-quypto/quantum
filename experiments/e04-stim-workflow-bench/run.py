"""StimBench runner.

    python run.py --build-expected            # run the reference solutions once and store their answers
    python run.py --self-test                 # references must pass, null and perturbed answers must fail
    python run.py --export prompts.jsonl      # prompts for an agent harness
    python run.py --solutions path/to/dir     # grade a directory of <task-id>.py files
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import tasks as task_defs  # noqa: E402

from qwb.sandbox import run_candidate  # noqa: E402

EXPECTED = HERE / "expected.json"


def evaluate(candidate, args: dict):
    """Runs inside the sandbox: call solve() and either return it (build mode) or check it."""
    sys.path.insert(0, args["here"])
    import numpy as np
    import stim

    import checkers
    import tasks

    task = next(t for t in tasks.build() if t.id == args["task"])
    got = candidate.solve()
    if args["mode"] == "build":
        if task.check == "handbuilt" and "ler_shots" in task.params:
            a, b = checkers._stats(got, 2_000_000)
            return {"any_detection": a, "raw_observable": b}
        if isinstance(got, stim.Circuit):
            return None
        if task.check == "sinter_table":
            return {f"{d}|{p}": e / s for (d, p), (s, e) in got.items()}
        return json.loads(json.dumps(got, default=lambda o: o.item() if isinstance(o, np.generic) else list(o)))
    ok, detail = checkers.CHECKERS[task.check](got, args["expected"], task.params)
    return {"passed": bool(ok), "detail": detail}


def _run(task, path: Path, mode: str, expected=None, timeout: float = 300.0):
    return run_candidate(path, Path(__file__).resolve(),
                         {"task": task.id, "mode": mode, "expected": expected, "here": str(HERE)}, timeout=timeout)


def grade(task, path: Path, expected) -> dict:
    r = _run(task, path, "check", expected.get(task.id))
    if not r.ok:
        return {"passed": False, "detail": r.error.splitlines()[-1][:200] if r.error else "error", "seconds": r.seconds}
    return {**r.value, "seconds": round(r.seconds, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-expected", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--export")
    ap.add_argument("--solutions")
    ap.add_argument("--out")
    a = ap.parse_args()
    all_tasks = task_defs.build()

    if a.export:
        with open(a.export, "w") as f:
            for t in all_tasks:
                f.write(json.dumps({"id": t.id, "family": t.family, "level": t.level, "prompt": t.full_prompt()}) + "\n")
        print(f"exported {len(all_tasks)} prompts")
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if a.build_expected:
            expected = {}
            for t in all_tasks:
                p = tmp / f"{t.id}.py"; p.write_text(t.reference)
                r = _run(t, p, "build", timeout=900)
                if not r.ok:
                    raise SystemExit(f"reference for {t.id} failed: {r.error}")
                expected[t.id] = r.value
                print(f"{t.id:10} {str(r.value)[:70]}  ({r.seconds:.1f}s)", flush=True)
            EXPECTED.write_text(json.dumps(expected, indent=1))
            return

        expected = json.loads(EXPECTED.read_text())
        if a.self_test:
            bad = 0
            for t in all_tasks:
                p = tmp / f"{t.id}.py"; p.write_text(t.reference)
                ref = grade(t, p, expected)
                n = tmp / f"{t.id}_null.py"; n.write_text("def solve():\n    return None\n")
                null = grade(t, n, expected)
                ok = ref["passed"] and not null["passed"]
                bad += not ok
                print(f"{t.id:10} reference={'pass' if ref['passed'] else 'FAIL'} null={'rejected' if not null['passed'] else 'ACCEPTED'} "
                      f"{ref['seconds']:.1f}s {'' if ok else ref['detail']}", flush=True)
            print(f"{len(all_tasks) - bad}/{len(all_tasks)} tasks behave correctly")
            raise SystemExit(1 if bad else 0)

        if a.solutions:
            rows = []
            for t in all_tasks:
                p = Path(a.solutions) / f"{t.id}.py"
                res = grade(t, p.resolve(), expected) if p.exists() else {"passed": False, "detail": "no solution", "seconds": 0}
                rows.append({"id": t.id, "family": t.family, "level": t.level, **res})
                print(f"{t.id:10} {'pass' if res['passed'] else 'fail'}  {res['detail']}", flush=True)
            passed = sum(r["passed"] for r in rows)
            print(f"passed {passed}/{len(rows)}")
            if a.out:
                Path(a.out).write_text(json.dumps({"passed": passed, "total": len(rows), "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
