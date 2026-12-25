"""StimBench runner.

    python run.py --build-expected            # run the reference solutions once and store their answers
    python run.py --self-test                 # references must pass, null and perturbed answers must fail
    python run.py --export prompts.jsonl      # prompts for an agent harness
    python run.py --solutions path/to/dir     # grade a directory of <task-id>.py files

Add --suite v2 or --suite v3 to any of these for version 2 or 3 (tasks_v2.py / tasks_v3.py). From version 2 on
the self-test also requires every task's plausible wrong solution to be rejected.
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

import importlib

from qwb.sandbox import run_candidate

SUITES = {"v1": ("tasks", "expected.json"), "v2": ("tasks_v2", "expected_v2.json"),
          "v3": ("tasks_v3", "expected_v3.json"), "v4": ("tasks_v4", "expected_v4.json"),
          "v5": ("tasks_v5", "expected_v5.json"), "v6": ("tasks_v6", "expected_v6.json")}
EXPECTED = HERE / "expected.json"  # version 1, kept for callers that import it


def suite(name: str):
    """Return (task module, expected-answers path) for a suite name."""
    mod, exp = SUITES[name]
    return importlib.import_module(mod), HERE / exp


def evaluate(candidate, args: dict):
    """Runs inside the sandbox: call solve() and either return it (build mode) or check it."""
    sys.path.insert(0, args["here"])
    import importlib

    import checkers
    import numpy as np
    import stim
    tasks = importlib.import_module(args.get("module", "tasks"))

    task = next(t for t in tasks.build() if t.id == args["task"])
    got = candidate.solve()
    if args["mode"] == "build":
        if task.check == "handbuilt" and "ler_shots" in task.params:
            a, b = checkers._stats(got, 2_000_000)
            return {"any_detection": a, "raw_observable": b}
        if task.check == "dem_matches":
            dem = got.detector_error_model(decompose_errors=False, flatten_loops=True, approximate_disjoint_errors=True)
            return {"dem": str(dem), "detectors": got.num_detectors, "observables": got.num_observables}
        if task.check == "decoder_bound":
            return {"reference_rate": checkers.decoder_rate(got, task.params)}
        if isinstance(got, stim.Circuit):
            return None
        if task.check == "sinter_table":
            return {f"{d}|{p}": e / s for (d, p), (s, e) in got.items()}
        return json.loads(json.dumps(got, default=lambda o: o.item() if isinstance(o, np.generic) else list(o)))
    ok, detail = checkers.CHECKERS[task.check](got, args["expected"], task.params)
    return {"passed": bool(ok), "detail": detail}


def _with_consts(task, path: Path) -> Path:
    """Copy the solution with the task's string constants defined at the top, as the prompt promises."""
    if not task.consts:
        return path
    head = "".join(f"{k} = {v!r}\n" for k, v in task.consts.items())
    out = Path(tempfile.mkdtemp(prefix="stimbench-")) / path.name
    out.write_text(head + path.read_text())
    return out


def _run(task, path: Path, mode: str, expected=None, timeout: float | None = None):
    return run_candidate(_with_consts(task, path), Path(__file__).resolve(),
                         {"task": task.id, "mode": mode, "expected": expected, "here": str(HERE), "module": task.module},
                         timeout=timeout or task.timeout)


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
    ap.add_argument("--suite", default="v1", choices=sorted(SUITES))
    ap.add_argument("--only", nargs="*", help="task ids to run (build-expected and self-test)")
    a = ap.parse_args()
    task_defs, expected_path = suite(a.suite)
    all_tasks = task_defs.build()
    picked = [t for t in all_tasks if not a.only or t.id in a.only]

    if a.export:
        with open(a.export, "w") as f:
            f.writelines(json.dumps({"id": t.id, "family": t.family, "level": t.level, "prompt": t.full_prompt()}) + "\n" for t in all_tasks)
        print(f"exported {len(all_tasks)} prompts")
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if a.build_expected:
            expected = json.loads(expected_path.read_text()) if a.only and expected_path.exists() else {}
            for t in picked:
                p = tmp / f"{t.id}.py"; p.write_text(t.reference)
                r = _run(t, p, "build", timeout=900)
                if not r.ok:
                    raise SystemExit(f"reference for {t.id} failed: {r.error}")
                expected[t.id] = r.value
                print(f"{t.id:10} {str(r.value)[:70]}  ({r.seconds:.1f}s)", flush=True)
            expected = {t.id: expected[t.id] for t in all_tasks if t.id in expected}
            expected_path.write_text(json.dumps(expected, indent=1) + "\n")
            return

        expected = json.loads(expected_path.read_text())
        if a.self_test:
            bad = 0
            for t in picked:
                p = tmp / f"{t.id}.py"; p.write_text(t.reference)
                ref = grade(t, p, expected)
                n = tmp / f"{t.id}_null.py"; n.write_text("def solve():\n    return None\n")
                null = grade(t, n, expected)
                ok = ref["passed"] and not null["passed"]
                line = (f"{t.id:10} reference={'pass' if ref['passed'] else 'FAIL'} "
                        f"null={'rejected' if not null['passed'] else 'ACCEPTED'}")
                if a.suite != "v1":
                    if not t.wrong:
                        ok, wrong = False, {"passed": True, "detail": "no wrong solution defined"}
                    else:
                        w = tmp / f"{t.id}_wrong.py"; w.write_text(t.wrong)
                        wrong = grade(t, w, expected)
                        ok = ok and not wrong["passed"]
                    line += f" wrong={'rejected' if not wrong['passed'] else 'ACCEPTED'} ({str(wrong['detail'])[:50]})"
                bad += not ok
                print(f"{line} {ref['seconds']:.1f}s {'' if ref['passed'] else ref['detail']}", flush=True)
            print(f"{len(picked) - bad}/{len(picked)} tasks behave correctly")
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
