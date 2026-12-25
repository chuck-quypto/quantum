"""Run a coding agent over the benchmark and grade what it writes.

    python agent.py --setup bare                     # one reply per task, no tools
    python agent.py --setup repair --families dec    # agent may run and fix its code
    python agent.py --agent gemini --model gemini-3-pro
    python agent.py --suite v2 --setup bare          # version 2 tasks

Solutions land in results/e04/<label>/<task-id>.py, the score in score.json, costs in the ledger.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import run as bench

from qwb.agents import run_agent
from qwb.ledger import Entry, Ledger
from qwb.referees.stats import wilson

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="claude")
    ap.add_argument("--model")
    ap.add_argument("--setup", default="bare", choices=["bare", "repair"])
    ap.add_argument("--families", nargs="*", help="task id prefixes, e.g. gen dec fix")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--suite", default="v1", choices=sorted(bench.SUITES))
    a = ap.parse_args()

    task_defs, expected_path = bench.suite(a.suite)
    label = f"{a.agent}-{a.model or 'default'}-{a.setup}" + ("" if a.suite == "v1" else f"-{a.suite}")
    out = ROOT / "results" / "e04" / label
    out.mkdir(parents=True, exist_ok=True)
    expected = json.loads(expected_path.read_text())
    todo = [t for t in task_defs.build() if not a.families or t.id.split("-")[0] in a.families]
    todo = todo[: a.limit or None]
    ledger, rows = Ledger(), []
    for t in todo:
        sol = out / f"{t.id}.py"
        usage = {}
        if not sol.exists():
            with tempfile.TemporaryDirectory() as tmp:
                res = run_agent(t.full_prompt(), tmp, agent=a.agent, setup=a.setup, model=a.model,
                                python_bin=sys.executable, timeout=a.timeout)
            if res.error.startswith("agent error"):
                raise SystemExit(f"stopping, nothing recorded for {t.id}: {res.error}")
            usage = res.usage
            sol.write_text(res.code or "# no code returned\n")
            if not res.code or "solve" not in res.code:  # keep the raw reply so a failure can be diagnosed
                sol.with_suffix(".reply.txt").write_text(res.text or "")
            ledger.add(Entry(experiment="e04", run=f"{label}:{t.id}", model=f"{a.agent}:{a.model or 'default'}",
                             tokens_in=int(usage.get("tokens_in") or 0), tokens_out=int(usage.get("tokens_out") or 0),
                             usd=float(usage.get("usd") or 0), wall_seconds=res.seconds,
                             note="models=" + ",".join(usage.get("models") or [])))
        g = bench.grade(t, sol.resolve(), expected)
        rows.append({"id": t.id, "family": t.family, "level": t.level, "usd": usage.get("usd"),
                     "models": usage.get("models"), **g})
        print(f"{t.id:10} {'pass' if g['passed'] else 'fail'}  {str(g['detail'])[:90]}", flush=True)
    k, n = sum(r["passed"] for r in rows), len(rows)
    lo, hi = wilson(k, n)
    print(f"{label}: passed {k}/{n} (95% interval {lo:.0%} to {hi:.0%})")
    (out / "score.json").write_text(json.dumps({"label": label, "passed": k, "total": n, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
