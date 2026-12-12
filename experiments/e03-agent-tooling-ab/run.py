"""E3: do tools make coding agents better at Qiskit?

Runs each benchmark task under several setups and grades the result with the
benchmark's own hidden test, executed in a subprocess.

    python run.py fetch                                   # clone the public benchmark repos into data/
    python run.py canonical --suite qhe-hard              # sanity check: reference solutions must pass here
    python run.py agent --suite qhe-hard --setups bare repair --limit 20 --agent claude
    python run.py report                                  # pass rates, intervals, paired tests, cost per solved task

Results append to results/e03/runs.jsonl and are resumable: a (suite, task, agent, model, setup, sample) that
already has a row is skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from qwb.agents import SETUPS, run_agent  # noqa: E402
from qwb.ledger import Entry, Ledger  # noqa: E402
from qwb.referees.stats import mcnemar, wilson  # noqa: E402

DATA = HERE / "data"
OUT = REPO / "results" / "e03"
SOURCES = {
    "qiskit-human-eval": "https://github.com/qiskit-community/qiskit-human-eval",
    "skills": "https://github.com/Qiskit/skills",
}
SUITES = {
    "qhe": "qiskit-human-eval/dataset/dataset_qiskit_test_human_eval.json",
    "qhe-hard": "qiskit-human-eval/dataset/dataset_qiskit_test_human_eval_hard.json",
}


def fetch() -> None:
    DATA.mkdir(exist_ok=True)
    for name, url in SOURCES.items():
        if not (DATA / name).exists():
            subprocess.run(["git", "clone", "-q", "--depth", "1", url, str(DATA / name)], check=True)
        rev = subprocess.run(["git", "-C", str(DATA / name), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        print(f"{name}: {rev}")


def load(suite: str) -> list[dict]:
    return json.loads((DATA / SUITES[suite]).read_text())


def grade(task: dict, code: str, timeout: float = 120.0) -> tuple[bool, str]:
    """Run the benchmark's hidden test against `code` in a fresh interpreter."""
    is_completion = task["prompt"].lstrip().startswith(("from ", "import ", "def "))
    body = (task["prompt"] + code) if (is_completion and f"def {task['entry_point']}" not in code) else code
    program = f"{body}\n\n{task['test']}\n\ncheck({task['entry_point']})\n"
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "prog.py"
        f.write_text(program)
        try:
            allowed = ("PATH", "SYSTEMROOT", "COMSPEC", "PATHEXT", "TMP", "TEMP")
            env = {k: os.environ[k] for k in allowed if k in os.environ}
            env.update({"MPLBACKEND": "Agg", "HOME": tmp, "USERPROFILE": tmp})
            p = subprocess.run(
                [sys.executable, str(f)], capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=timeout, cwd=tmp, env=env,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
    return p.returncode == 0, (p.stderr.strip().splitlines() or [""])[-1][:200]


def canonical(suite: str) -> None:
    tasks = load(suite)
    bad = []
    for t in tasks:
        ok, why = grade(t, t["canonical_solution"] if "def " + t["entry_point"] in t["canonical_solution"]
                        else t["prompt"] + t["canonical_solution"])
        if not ok:
            bad.append((t["task_id"], why))
    print(f"{suite}: {len(tasks) - len(bad)}/{len(tasks)} reference solutions pass in this environment")
    for tid, why in bad:
        print(f"  {tid}: {why}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"canonical-{suite}.json").write_text(json.dumps({"total": len(tasks), "failing": bad}, indent=1))


def done_keys() -> set[tuple]:
    f = OUT / "runs.jsonl"
    if not f.exists():
        return set()
    return {(r["suite"], r["task"], r["agent"], r["model"], r["setup"], r["sample"])
            for r in map(json.loads, f.read_text().splitlines()) if r}


def agent_runs(a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = load(a.suite)
    skip_file = OUT / f"canonical-{a.suite}.json"
    broken = {tid for tid, _ in json.loads(skip_file.read_text())["failing"]} if skip_file.exists() else set()
    tasks = [t for t in tasks if t["task_id"] not in broken and (not a.difficulty or t.get("difficulty_scale") in a.difficulty)]
    tasks = tasks[a.offset: a.offset + a.limit if a.limit else None]
    seen = done_keys()
    ledger = Ledger(REPO / "results" / "ledger.jsonl")
    for t in tasks:
        for setup in a.setups:
            for s in range(a.samples):
                key = (a.suite, t["task_id"], a.agent, a.model or "default", setup, s)
                if key in seen:
                    continue
                with tempfile.TemporaryDirectory() as tmp:
                    res = run_agent(t["prompt"], tmp, agent=a.agent, setup=setup, model=a.model,
                                    skills_dir=DATA / "skills" / "skills", python_bin=sys.executable, timeout=a.timeout)
                if res.error.startswith("agent error"):
                    raise SystemExit(f"stopping, nothing recorded for this run: {res.error}")
                passed, why = grade(t, res.code) if res.code else (False, res.error or "no code")
                row = {"suite": a.suite, "task": t["task_id"], "difficulty": t.get("difficulty_scale"), "agent": a.agent,
                       "model": a.model or "default", "setup": setup, "sample": s, "passed": passed, "why": why,
                       "seconds": res.seconds, **{k: res.usage.get(k) for k in ("usd", "tokens_in", "tokens_out", "turns")}}
                with (OUT / "runs.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                ledger.add(Entry(experiment="e03", run=f"{a.suite}:{t['task_id']}:{setup}:{s}", model=f"{a.agent}:{a.model or 'default'}",
                                 tokens_in=int(res.usage.get("tokens_in") or 0), tokens_out=int(res.usage.get("tokens_out") or 0),
                                 usd=float(res.usage.get("usd") or 0), wall_seconds=res.seconds, note="pass" if passed else "fail"))
                print(f"{t['task_id']:22} {setup:7} {'pass' if passed else 'fail'} {res.seconds:6.1f}s {why[:60]}", flush=True)


def report() -> None:
    rows = [json.loads(x) for x in (OUT / "runs.jsonl").read_text().splitlines() if x]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["suite"], r["agent"], r["model"], r["setup"])].append(r)
    print(f"{'suite':10}{'agent':8}{'model':18}{'setup':8}{'n':>5}{'pass':>7}{'95% interval':>18}{'usd/solved':>12}{'sec/task':>10}")
    for key, rs in sorted(groups.items()):
        k, n = sum(r["passed"] for r in rs), len(rs)
        lo, hi = wilson(k, n)
        usd = sum(r["usd"] or 0 for r in rs)
        print(f"{key[0]:10}{key[1]:8}{key[2]:18}{key[3]:8}{n:>5}{k / n:>7.1%}{f'{lo:.1%} to {hi:.1%}':>18}"
              f"{(usd / k if k else float('nan')):>12.3f}{sum(r['seconds'] for r in rs) / n:>10.1f}")
    # paired tests between setups on the tasks both have, first sample only
    by = defaultdict(dict)
    for r in rows:
        if r["sample"] == 0:
            by[(r["suite"], r["agent"], r["model"], r["setup"])][r["task"]] = r["passed"]
    keys = sorted(by)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if a[:3] != b[:3]:
                continue
            common = sorted(set(by[a]) & set(by[b]))
            if len(common) < 5:
                continue
            m = mcnemar([not by[a][t] for t in common], [not by[b][t] for t in common])
            print(f"paired {a[0]} {a[3]} vs {b[3]} on {len(common)} tasks: only {a[3]} failed {m['only_a_wrong']}, "
                  f"only {b[3]} failed {m['only_b_wrong']}, p = {m['p_value']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    c = sub.add_parser("canonical"); c.add_argument("--suite", required=True, choices=list(SUITES))
    g = sub.add_parser("agent")
    g.add_argument("--suite", required=True, choices=list(SUITES))
    g.add_argument("--setups", nargs="+", default=["bare"], choices=list(SETUPS))
    g.add_argument("--agent", default="claude"); g.add_argument("--model")
    g.add_argument("--limit", type=int, default=0); g.add_argument("--offset", type=int, default=0)
    g.add_argument("--difficulty", nargs="*", choices=["basic", "intermediate", "difficult"])
    g.add_argument("--samples", type=int, default=1); g.add_argument("--timeout", type=float, default=900.0)
    sub.add_parser("report")
    a = ap.parse_args()
    {"fetch": fetch, "canonical": lambda: canonical(a.suite), "agent": lambda: agent_runs(a), "report": report}[a.cmd]()
