#!/usr/bin/env bash
# E11 rule agents, end to end on the workbench machine (WSL). No QPU. Agent calls use the Claude plan.
# Usage: nohup bash run_rule_agents.sh > ~/e11r.log 2>&1 &
set -euo pipefail
BRANCH=claude/project-thread-ur5hok
PY="${PY:-$HOME/quantum/.venv/bin/python}"
cd "$(dirname "$0")/../.."
S=experiments/e11-ten-qpu-minutes/rule_agents.py
echo "=== E11 rule agents start $(date -u +%FT%TZ) HEAD $(git rev-parse --short HEAD)"
echo "--- agents"; "$PY" "$S" agents --backend ibm_fez --attempts 3
git add results/e11/rule-agents/ibm_fez results/ledger.jsonl
git commit -qm "E11 rule agents: prompts, replies and solutions [skip ci]" || true
git push -q origin "HEAD:$BRANCH" || echo "WARN: push of agent replies failed"
echo "--- score $(date -u +%FT%TZ)"; "$PY" "$S" score --backend ibm_fez
git add results/e11/rule-agents/ibm_fez
git commit -qm "E11 rule agents: scores [skip ci]" || true
git push -q origin "HEAD:$BRANCH" || echo "WARN: push of scores failed"
echo "=== E11 rule agents done $(date -u +%FT%TZ)"
