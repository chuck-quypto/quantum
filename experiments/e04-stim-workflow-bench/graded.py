"""Graded score for the decoder suites, from answers already scored (no model calls).

Pass or fail stopped separating the top models in versions 5 and 6, so this scores each answer by its
logical error rate relative to the suite's reference decoder (1.0 = as good as the reference; lower is better),
and reports cost beside it (from the ledger). A failed or crashed answer has no rate and is counted separately.

    python experiments/e04-stim-workflow-bench/graded.py --suites v5 v6 [--out results/e04/graded.json]

A run folder's `regrade-*.json` (a later grading of a saved answer, e.g. on the promised number of cores)
replaces that task's row.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results" / "e04"
RATE = re.compile(r"logical error rate ([0-9.]+)")


def model_of(label: str, suite: str) -> str:
    """claude-claude-opus-5-6-bare-v6-r1 -> claude-opus-5-6."""
    core = label.split(f"-bare-{suite}")[0]
    return core.removeprefix("claude-") if core.startswith("claude-claude-") else core


def rows_of(run: Path) -> list[dict]:
    rows = {r["id"]: r for r in json.loads((run / "score.json").read_text())["rows"]}
    for f in sorted(run.glob("regrade-*.json")):
        r = json.loads(f.read_text())["row"]
        rows[r["id"]] = {**rows.get(r["id"], {}), **r}
    return list(rows.values())


def ledger_cost() -> dict:
    """Spend per run label from the ledger. score.json rows lose their cost when a rerun reuses a saved answer."""
    cost = defaultdict(float)
    for line in (RESULTS.parent / "ledger.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e.get("experiment") == "e04" and ":" in str(e.get("run", "")):
            cost[e["run"].rsplit(":", 1)[0]] += float(e.get("usd") or 0)
    return cost


def graded(suites: list[str]) -> dict:
    out, spend = {}, ledger_cost()
    for suite in suites:
        ref = {k: v["reference_rate"] for k, v in json.loads((HERE / f"expected_{suite}.json").read_text()).items()}
        per = defaultdict(lambda: {"ratios": [], "failed": [], "usd": 0.0, "runs": 0, "answers": 0})
        for run in sorted(RESULTS.glob(f"*-bare-{suite}-r*")):
            m = per[model_of(run.name, suite)]
            m["runs"] += 1
            m["usd"] += spend.get(run.name, 0.0)
            for r in rows_of(run):
                m["answers"] += 1
                hit = RATE.search(str(r.get("detail", "")))
                if hit and r["id"] in ref:
                    m["ratios"].append((r["id"], float(hit.group(1)) / ref[r["id"]], bool(r["passed"])))
                else:
                    m["failed"].append(r["id"])
        out[suite] = {}
        for model, m in sorted(per.items()):
            ratios = [x for _, x, _ in m["ratios"]]
            out[suite][model] = {
                "runs": m["runs"], "answers": m["answers"], "rated": len(ratios), "no_rate": m["failed"],
                "passed": sum(p for *_, p in m["ratios"]),
                "geo_mean_ratio": round(math.exp(sum(map(math.log, ratios)) / len(ratios)), 3) if ratios else None,
                "worst_ratio": round(max(ratios), 3) if ratios else None,
                "per_task": {t: [round(x, 2) for tt, x, _ in m["ratios"] if tt == t] for t in sorted(ref)},
                "usd": round(m["usd"], 2), "usd_per_answer": round(m["usd"] / m["answers"], 2) if m["answers"] else None,
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", nargs="+", default=["v5", "v6"])
    ap.add_argument("--out")
    a = ap.parse_args()
    res = graded(a.suites)
    for suite, models in res.items():
        print(f"\n{suite}: error rate / reference (1.0 = reference; lower is better)")
        print("| Model | Answers | Passed | Geometric mean | Worst | Per task | Cost | Cost per answer |")
        print("|---|---|---|---|---|---|---|---|")
        for model, s in models.items():
            tasks = "; ".join(f"{t} {', '.join(map(str, v))}" for t, v in s["per_task"].items() if v)
            print(f"| {model} | {s['answers']} | {s['passed']} | {s['geo_mean_ratio']} | {s['worst_ratio']} | {tasks} "
                  f"| ${s['usd']:.2f} | ${s['usd_per_answer']:.2f} |")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
