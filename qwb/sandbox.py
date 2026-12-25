"""Run model-written code in a separate process with a time limit.

This is isolation against accidents (infinite loops, crashes, stray prints), not a
security boundary. Run untrusted search loops inside a container or cloud session.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path

from qwb.agents import run_group


@dataclass
class RunResult:
    ok: bool
    value: object = None
    error: str = ""
    seconds: float = 0.0


_RUNNER = textwrap.dedent(
    """
    import importlib.util, json, sys, time, traceback
    spec = importlib.util.spec_from_file_location("candidate", sys.argv[1])
    out = {"ok": False}
    t = time.perf_counter()
    try:
        mod = importlib.util.module_from_spec(spec); sys.modules["candidate"] = mod; spec.loader.exec_module(mod)
        harness = importlib.util.spec_from_file_location("harness", sys.argv[2])
        h = importlib.util.module_from_spec(harness); harness.loader.exec_module(h)
        out = {"ok": True, "value": h.evaluate(mod, json.loads(sys.argv[3]))}
    except BaseException as e:
        out = {"ok": False, "error": "".join(traceback.format_exception_only(type(e), e)).strip()[-2000:]}
    out["seconds"] = time.perf_counter() - t
    print("\\n__QWB_RESULT__" + json.dumps(out))
    """
)


_ALLOWED_ENV_KEYS = ("PATH", "SYSTEMROOT", "COMSPEC", "PATHEXT", "TMP", "TEMP", "HOME", "USERPROFILE", "MPLBACKEND")


def _minimal_env(tmp: str) -> dict[str, str]:
    env = {k: os.environ[k] for k in _ALLOWED_ENV_KEYS if k in os.environ}
    env["HOME"] = tmp
    env["USERPROFILE"] = tmp
    env["MPLBACKEND"] = "Agg"
    return env


def run_candidate(candidate: str | Path, harness: str | Path, args: dict | None = None,
                  *, timeout: float = 120.0, python: str = sys.executable) -> RunResult:
    """Import `candidate` and call `harness.evaluate(candidate_module, args)` in a subprocess."""
    with tempfile.TemporaryDirectory() as tmp:
        runner = Path(tmp) / "runner.py"
        runner.write_text(_RUNNER)
        try:
            proc = run_group([python, "-I", str(runner), str(candidate), str(harness), json.dumps(args or {})],
                             "", timeout, cwd=tmp, env=_minimal_env(tmp))  # kills a decoder's workers too
        except subprocess.TimeoutExpired:
            return RunResult(ok=False, error=f"timeout after {timeout:.0f}s", seconds=timeout)
    marker = "__QWB_RESULT__"
    if marker not in proc.stdout:
        return RunResult(ok=False, error=(proc.stderr or proc.stdout)[-2000:] or "no result")
    payload = json.loads(proc.stdout.rsplit(marker, 1)[1])
    return RunResult(ok=payload["ok"], value=payload.get("value"), error=payload.get("error", ""),
                     seconds=payload.get("seconds", 0.0))
