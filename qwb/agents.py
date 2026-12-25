"""Run a coding agent headlessly on one task, in a controlled setup.

Setups (what the agent is allowed to use):
  bare    no tools at all; one reply, code is taken from it
  repair  shell and file tools; the agent may run its code and fix it before finishing
  docs    no built-in tools; only the Qiskit documentation MCP server
  skills  no shell; IBM's Qiskit agent skills are installed and the agent may read them

The agent never sees the tests. Token counts and cost come from the CLI's own JSON
report where it provides one.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

SETUPS = ("bare", "repair", "docs", "skills")

DOCS_MCP = {"mcpServers": {"qiskit-docs": {"command": "qiskit-docs-mcp-server", "args": []}}}


def run_group(cmd: list[str], stdin_text: str, timeout: float, **kw) -> subprocess.CompletedProcess:
    """Like subprocess.run with captured text output, but on POSIX the command's whole process group is killed
    when the call ends for any reason (finish, timeout, interrupt). A CLI that relaunches itself as a child
    would otherwise keep running, and spending, after a timeout or a budget stop."""
    posix = os.name == "posix"
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            encoding="utf-8", errors="replace", start_new_session=posix, **kw)
    try:
        out, err = proc.communicate(stdin_text, timeout=timeout)
        return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
    finally:
        if posix:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            proc.kill()
        proc.wait()

REPLY_RULE = ("You have no tools in this session: do not write tool calls or invent their output. "
              "Reply with one Python code block containing the complete solution file and nothing else.")
FILE_RULE = ("Write the complete solution to solution.py in the current directory. You may run Python to test it; "
             "the `python` on PATH has the needed packages. Finish when solution.py is correct.")


@dataclass
class AgentResult:
    code: str | None
    text: str = ""
    usage: dict = field(default_factory=dict)
    seconds: float = 0.0
    error: str = ""


def extract_code(reply: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", reply, flags=re.S)
    if blocks:
        return max(blocks, key=len)
    return reply if ("def " in reply or "import " in reply) else None


def _claude_cmd(setup: str, model: str | None, workdir: Path) -> list[str]:
    cmd = ["claude", "-p", "--output-format", "json", "--strict-mcp-config"]
    if model:
        cmd += ["--model", model]
    if setup == "bare":
        cmd += ["--tools", ""]
    elif setup == "repair":
        cmd += ["--tools", "Bash,Read,Write,Edit", "--allowedTools", "Bash,Read,Write,Edit"]
    elif setup == "docs":
        cfg = workdir / "mcp.json"
        cfg.write_text(json.dumps(DOCS_MCP))
        cmd += ["--tools", "", "--mcp-config", str(cfg), "--allowedTools", "mcp__qiskit-docs"]
    elif setup == "skills":
        cmd += ["--tools", "Skill,Read", "--allowedTools", "Skill,Read"]
    else:
        raise ValueError(f"unknown setup {setup}")
    return cmd


def run_agent(prompt: str, workdir: str | Path, *, agent: str = "claude", setup: str = "bare", model: str | None = None,
              skills_dir: str | Path | None = None, python_bin: str | Path | None = None,
              timeout: float = 900.0) -> AgentResult:
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if python_bin:
        env["PATH"] = f"{Path(python_bin).resolve().parent}{os.pathsep}{env['PATH']}"
    if setup == "skills":
        if not skills_dir:
            raise ValueError("skills setup needs skills_dir")
        shutil.copytree(skills_dir, workdir / ".claude" / "skills", dirs_exist_ok=True)

    full = prompt.rstrip() + "\n\n" + (FILE_RULE if setup == "repair" else REPLY_RULE)
    if agent == "claude":
        cmd = _claude_cmd(setup, model, workdir)
    elif agent == "gemini":
        if setup != "bare":
            raise NotImplementedError("gemini setups beyond bare are configured per machine; see experiments/e03")
        cmd = ["gemini", "-p"] + (["-m", model] if model else [])
    else:
        cmd = shlex.split(agent)

    t0 = time.perf_counter()
    try:
        proc = run_group(cmd, full, timeout, cwd=workdir, env=env)
    except subprocess.TimeoutExpired:
        return AgentResult(code=None, error="timeout", seconds=timeout)
    except FileNotFoundError as e:
        return AgentResult(code=None, error=f"agent not installed: {e}")
    seconds = time.perf_counter() - t0

    text, usage = proc.stdout, {}
    try:
        env_json = json.loads(proc.stdout)
        text = env_json.get("result", "") or ""
        if env_json.get("is_error"):  # usage limit, auth failure and similar: not the model's answer
            return AgentResult(code=None, text=text, seconds=round(seconds, 2), error=f"agent error: {text[:200]}")
        u = env_json.get("usage", {})
        usage = {"usd": env_json.get("total_cost_usd", 0.0), "turns": env_json.get("num_turns", 1),
                 "tokens_in": u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0)
                 + u.get("cache_creation_input_tokens", 0),
                 "tokens_out": u.get("output_tokens", 0),
                 "models": sorted((env_json.get("modelUsage") or {}).keys())}
    except (json.JSONDecodeError, AttributeError):
        if agent == "claude" and proc.returncode != 0:
            # The CLI crashed or exited before replying (seen 2026-12-18: 2.6 s, no output). That is not the
            # model's answer, so callers must not grade it as a failed solution.
            return AgentResult(code=None, text=text, seconds=round(seconds, 2),
                               error=f"agent error: exit {proc.returncode}, no JSON reply: {(proc.stderr or '')[-200:]}")

    solution = workdir / "solution.py"
    code = solution.read_text() if (setup == "repair" and solution.exists()) else extract_code(text)
    err = "" if proc.returncode == 0 else (proc.stderr or "")[-500:]
    return AgentResult(code=code, text=text, usage=usage, seconds=round(seconds, 2), error=err)
