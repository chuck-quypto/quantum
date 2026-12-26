"""Propose-and-score search loop for E1.

A proposer (any command that reads a prompt on stdin and prints a reply) is asked
for a better `build(n)`. The referee scores every reply. Correct candidates enter an
archive; the best few are shown to the proposer on the next round.

    python search.py --task popcount --rounds 20 --proposer claude
    python search.py --task adder --rounds 5 --proposer "gemini -p"
    python search.py --task adder --rounds 2 --proposer mock      # no model, tests the plumbing
    python search.py --task lookup --rounds 4 --proposer claude --seed-candidates candidates/lookup_naive.py

The proposer never grades itself: the only signal it gets is the referee's verdict.
Every round is written to the cost ledger.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import tasks  # noqa: E402
from evaluate import referee  # noqa: E402

from qwb.ledger import Entry, Ledger  # noqa: E402

API = '''
from qwb.referees.reversible import ReversibleCircuit
c = ReversibleCircuit(n_qubits)      # qubits are numbered from 0
c.x(t)                               # NOT
c.cx(control, t)                     # CNOT
c.ccx(a, b, t)                       # Toffoli, costs 1
c.and_compute(a, b, t)               # t must be 0; sets t = a AND b; costs 1 Toffoli
c.and_uncompute(a, b, t)             # t must equal a AND b; resets t to 0; costs 0 Toffolis
'''

PRESETS = {
    # Tools are disabled so the model can only answer with code. JSON output carries usage and cost.
    "claude": 'claude -p --output-format json --tools "" --strict-mcp-config',
    # Gemini CLI headless mode. -p needs an argument; the prompt itself comes on stdin. Pin the model with
    # a custom proposer string such as 'gemini -p "" --output-format json -m gemini-2.5-pro'.
    "gemini": 'gemini -p "" --output-format json',
}

MOCK = '''```python
from qwb.referees.reversible import ReversibleCircuit
def build(n):
    c = ReversibleCircuit(2 * n + 1)
    for i in range(n):
        c.cx(i, n + i)
    return c
```'''


def cost_text(task: str) -> str:
    exhaustive, sampled, report = tasks.SIZES[task]
    checked = f"every input for n = {exhaustive[0]} to {exhaustive[-1]}"
    if sampled:
        checked += " and random inputs at n = " + " and ".join(map(str, sampled))
    return (f"Cost: an independent referee checks {checked}, then scores Toffoli count times total qubits, "
            f"summed over n = {' and n = '.join(map(str, report))}. Lower is better. "
            "Any wrong output or dirty ancilla scores nothing.")


def prompt_for(task: str, archive: list[dict], failures: list[str]) -> str:
    parts = [
        "You are designing a reversible circuit for a fault-tolerant quantum computer.",
        f"Task: {task}. {tasks.DESCRIPTIONS[task].strip()}",
        "Write a Python function build(n) that returns the circuit for any n >= 1. Extra ancilla qubits may be "
        "appended after the fixed registers and must end at zero.",
        cost_text(task),
        "API:" + API,
    ]
    if archive:
        parts.append("Best verified candidates so far (lower score is better):")
        for a in archive[:3]:
            parts.append(f"# score {a['score']}, Toffolis {a['toffoli']}, qubits {a['qubits']}\n{a['code']}")
    if failures:
        parts.append("Recent rejected attempts and the referee's reason:")
        parts.extend(f"- {f}" for f in failures[-3:])
    parts.append("Reply with one Python code block containing the complete file. No commentary.")
    return "\n\n".join(parts)


def run_group(cmd: list[str], prompt: str, timeout: float) -> subprocess.CompletedProcess:
    """subprocess.run, but the proposer's whole process group is killed when the call ends for any reason.

    The Gemini CLI relaunches itself as a child, so killing only the first process on a timeout would leave
    the real one running and using quota.
    """
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True)
    try:
        out, err = proc.communicate(prompt, timeout=timeout)
        return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def call(proposer: str, prompt: str, timeout: float) -> tuple[str, dict]:
    if proposer == "mock":
        return MOCK, {}
    cmd = PRESETS.get(proposer, proposer)
    try:
        proc = run_group(shlex.split(cmd), prompt, timeout)
    except subprocess.TimeoutExpired:
        # Not the model's answer: record the round as empty instead of crashing the whole run (18 Dec 2026).
        return "", {"timeout": True}
    text, usage = proc.stdout, {}
    try:  # Claude Code's JSON envelope
        env = json.loads(proc.stdout)
        text = env.get("result", "")
        u = env.get("usage", {})
        usage = {"usd": env.get("total_cost_usd", 0.0),
                 "tokens_in": u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0)
                 + u.get("cache_creation_input_tokens", 0),
                 "tokens_out": u.get("output_tokens", 0)}
        thinking = (u.get("output_tokens_details") or {}).get("thinking_tokens")
        if thinking is not None:
            usage["tokens_thinking"] = thinking
        if env.get("is_error") or str(env.get("subtype", "")).startswith("error"):
            usage["error"] = f"{env.get('subtype')}: {text[:200]}"
        if "response" in env and "result" not in env:  # Gemini CLI's JSON envelope
            text = env.get("response") or ""
            models = (env.get("stats") or {}).get("models") or {}
            toks = [m.get("tokens") or {} for m in models.values()]
            usage = {"usd": 0.0,  # covered by the Google plan; the CLI reports no price
                     "tokens_in": sum(t.get("prompt", 0) for t in toks),
                     "tokens_out": sum(t.get("candidates", 0) + t.get("thoughts", 0) for t in toks),
                     "models": sorted(models)}
            if env.get("tool_attempts"):  # agy_proposer.py: calls the model tried and the wrapper denied
                usage["tool_attempts"] = env["tool_attempts"]
            if env.get("error"):
                usage["error"] = str(env["error"])[:300]
    except (json.JSONDecodeError, AttributeError):
        pass
    if proc.returncode and not text:
        usage.setdefault("error", f"exit {proc.returncode}: {proc.stderr.strip()[-300:]}")
    return text, usage


def extract_code(reply: str) -> str | None:
    blocks = re.findall(r"```(?:python)?\n(.*?)```", reply, flags=re.S)
    code = max(blocks, key=len) if blocks else reply
    return code if "def build" in code else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(tasks.TASKS))
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--proposer", default="mock", help="claude, gemini, mock, or a shell command reading stdin")
    ap.add_argument("--label", default="", help="model label for the ledger, e.g. the model id")
    ap.add_argument("--seed-candidates", nargs="*", default=[], help="files to seed the archive with")
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--budget-usd", type=float, default=None,
                    help="stop before a round that could take this run past this spend")
    ap.add_argument("--stop-on-empty", action="store_true",
                    help="stop (exit 3) after a round that returned nothing and cost $0, e.g. a usage limit")
    ap.add_argument("--max-prompt-bytes", type=int, default=None,
                    help="show fewer earlier candidates if the prompt is longer than this (agy cuts messages at ~190 KB)")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so a stop also runs run_group's cleanup

    run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{a.task}-{(a.label or a.proposer).split()[0]}"
    out = REPO / "results" / "e01" / run_id
    out.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(REPO / "results" / "ledger.jsonl")
    archive: list[dict] = []
    failures: list[str] = []

    for path in a.seed_candidates:
        v = referee(path, a.task)
        if v["correct"]:
            archive.append({"code": Path(path).read_text(), "score": v["score"], "toffoli": v["toffoli"],
                            "qubits": v["qubits"], "round": -1})
    archive.sort(key=lambda r: r["score"])
    seen = {Path(p).read_text().strip() for p in a.seed_candidates}  # to flag replies that repeat an earlier candidate

    log = []
    spent, dearest, status = 0.0, 0.0, 0

    def save() -> None:  # after every round, so a stopped run still leaves its log and best
        (out / "log.json").write_text(json.dumps(log, indent=2))
        if archive:
            (out / "best.py").write_text(archive[0]["code"])

    for r in range(a.rounds):
        if a.budget_usd is not None and spent + dearest > a.budget_usd:
            print(f"budget: spent ${spent:.2f}, dearest round ${dearest:.2f}, cap ${a.budget_usd:.2f}; stopping",
                  flush=True)
            status = 4
            break
        t0 = time.perf_counter()
        shown = archive[:3]
        prompt = prompt_for(a.task, shown, failures)
        while a.max_prompt_bytes and len(shown) > 1 and len(prompt.encode()) > a.max_prompt_bytes:
            shown = shown[:-1]  # drop the weakest example rather than let the CLI cut off the instructions
            prompt = prompt_for(a.task, shown, failures)
        reply, usage = call(a.proposer, prompt, a.timeout)
        usage |= {"prompt_bytes": len(prompt.encode()), "examples_shown": len(shown)}
        code = extract_code(reply)
        cand = out / f"round{r:03d}.py"
        reason = ("proposer timed out" if usage.get("timeout") else
                  f"proposer error: {usage['error']}" if usage.get("error") else "no build() in reply")
        verdict = {"correct": False, "reason": reason}
        if code:
            cand.write_text(code)
            verdict = referee(cand, a.task)
        copy = bool(code) and code.strip() in seen
        if copy:
            verdict = {**verdict, "copy": True,
                       "reason": "identical to an earlier candidate; propose a different circuit"}
        elif code:
            seen.add(code.strip())
        if verdict["correct"] and not copy:
            archive.append({"code": code, "score": verdict["score"], "toffoli": verdict["toffoli"],
                            "qubits": verdict["qubits"], "round": r})
            archive.sort(key=lambda x: x["score"])
        else:
            failures.append(str(verdict.get("reason", ""))[:300])
        best = archive[0]["score"] if archive else None
        log.append({"round": r, "correct": verdict["correct"], "score": verdict.get("score"), "best": best,
                    "reason": verdict.get("reason"), "copy": copy, **usage})
        ledger.add(Entry(experiment="e01", run=f"{run_id}:r{r}", model=a.label or a.proposer,
                         tokens_in=int(usage.get("tokens_in", 0)), tokens_out=int(usage.get("tokens_out", 0)),
                         usd=float(usage.get("usd", 0.0)), wall_seconds=round(time.perf_counter() - t0, 2),
                         note=f"{a.task} score={verdict.get('score')}" + (" copy" if copy else "")
                         + (f" models={','.join(usage['models'])}" if usage.get("models") else "")))
        usd = float(usage.get("usd", 0.0))
        spent, dearest = spent + usd, max(dearest, usd)
        print(f"round {r}: correct={verdict['correct']} score={verdict.get('score')} best={best} "
              f"{'COPY ' if copy else ''}"
              f"usd={usd:.2f}", flush=True)
        save()
        # A usage limit or sign-in failure: an error, or nothing generated at $0 (Gemini always reports $0).
        if a.stop_on_empty and not code and (usage.get("error") or (usd == 0.0 and not usage.get("tokens_out"))):
            print(f"empty round {r} at $0; stopping. rounds done: {r}", flush=True)
            status = 3
            break

    save()
    print(f"wrote {out}")
    sys.exit(status)


if __name__ == "__main__":
    main()
