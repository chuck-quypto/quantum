"""Proposer for search.py that uses the Antigravity CLI (agy), signed in to a Google plan.

    python search.py --task qrom --rounds 4 --proposer "python agy_proposer.py gemini-4-neon-high" --label gemini-4-neon-high

Reads the prompt on stdin and prints the Gemini CLI's JSON envelope, which search.py already understands.
agy has no switch that turns its tools off, so each call runs in a new empty folder whose hook denies every
tool call, matching the Claude proposer (--tools ""). Attempts are listed on stderr and in the envelope.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

model, prompt = sys.argv[1], sys.stdin.read()
with tempfile.TemporaryDirectory(prefix="agy-box-") as box:
    tried = Path(box, ".agents", "tried.log")
    tried.parent.mkdir()
    # The hook runs in .agents/. It prints its verdict first, so a logging problem cannot let a call through.
    hook = {"type": "command", "command": """echo '{"decision":"deny","reason":"Tools are off. Answer directly."}'; """
                                          "cat >> tried.log; echo >> tried.log"}
    Path(box, ".agents", "hooks.json").write_text(json.dumps(
        {"no-tools": {"PreToolUse": [{"matcher": "*", "hooks": [hook]}]}}))
    env = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "GOOGLE_API_KEY")}  # plan only
    p = subprocess.run(["agy", "--no-server", "--disable-slash-commands", "--model", model,
                        "--input-format", "stream-json", "--output-format", "stream-json"],
                       # not "-p <prompt>": Linux refuses a single argument over 128 KB, and prompts get there
                       input=json.dumps({"event": "user", "message": {"role": "user", "content": prompt}}) + "\n",
                       cwd=box, env=env, capture_output=True, text=True)
    attempts = []
    if tried.exists():
        for line in tried.read_text().splitlines():
            if line.strip():
                try:
                    attempts.append(json.loads(line)["toolCall"]["name"])
                except (ValueError, KeyError, TypeError):
                    attempts.append("unreadable")
    left = sorted(f.name for f in Path(box).iterdir() if f.name != ".agents")
r = None
for line in p.stdout.splitlines():
    if line.startswith('{"event":"result"'):
        r = json.loads(line)["result"]
if r is None:
    sys.exit(f"agy exit {p.returncode}: {(p.stderr or p.stdout)[-300:]}")
u = r.get("usage") or {}
out = {"response": r.get("response") or "", "tool_attempts": attempts, "files_left": left,
       # agy's output_tokens already include its thinking tokens
       "stats": {"models": {model: {"tokens": {"prompt": u.get("input_tokens", 0) + u.get("cache_read_tokens", 0),
                                               "candidates": u.get("output_tokens", 0)}}}}}
if r.get("status") != "SUCCESS":
    out["error"] = f"{r.get('status')}: {r.get('error') or out['response'][:200]}"
if attempts:
    print("denied tool calls: " + ", ".join(attempts), file=sys.stderr)
print(json.dumps(out))
