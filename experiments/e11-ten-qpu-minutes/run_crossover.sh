#!/usr/bin/env bash
# E11 crossover, end to end on the workbench machine (WSL, ~/quantum venv). Run with nohup.
# Usage: QWB_ALLOW_QPU=1 nohup bash run_crossover.sh <budget_seconds> > ~/e11x.log 2>&1 &
# The budget is the total the guard may count in IBM's rolling 28-day window
# (already-counted seconds + this run's allowance). It stops before hardware if any step fails.
set -euo pipefail
BUDGET="${1:?budget seconds}"
BRANCH=claude/project-thread-ur5hok
PY="${PY:-$HOME/quantum/.venv/bin/python}"
cd "$(dirname "$0")/../.."
S=experiments/e11-ten-qpu-minutes/crossover.py
echo "=== E11 crossover start $(date -u +%FT%TZ) HEAD $(git rev-parse --short HEAD)"
echo "--- design";  "$PY" "$S" design  --backend ibm_fez
echo "--- predict"; "$PY" "$S" predict --backend ibm_fez
git add results/e11/crossover/ibm_fez/design.json results/e11/crossover/ibm_fez/predictions.json \
        results/e11/crossover/ibm_fez/calibration.json results/e11/crossover/ibm_fez/arms.qpy
git commit -qm "E11 crossover: design and predictions recorded before hardware [skip ci]" || true
git push -q origin "HEAD:$BRANCH" || echo "WARN: push of predictions failed"
echo "--- run $(date -u +%FT%TZ)"
"$PY" "$S" run --backend ibm_fez --budget "$BUDGET"
git add results/e11/crossover/ibm_fez/hardware-raw.json results/e11/crossover/ibm_fez/hardware-summary.json \
        results/ledger.jsonl
git commit -qm "E11 crossover: ibm_fez hardware results [skip ci]" || true
git push -q origin "HEAD:$BRANCH" || echo "WARN: push of results failed"
echo "=== E11 crossover done $(date -u +%FT%TZ)"
