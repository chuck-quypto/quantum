#!/usr/bin/env bash
# Run E12 v2 in its own worktree (~/e12v2) on the WSL machine, then push the results.
# Usage: nohup bash run_wsl.sh > ~/e12v2.log 2>&1 &
set -euo pipefail
BR=claude/project-thread-uqrqxu
cd ~/quantum
git fetch origin "$BR"
if [ ! -d ~/e12v2 ]; then git worktree add --detach ~/e12v2 FETCH_HEAD; fi
cd ~/e12v2
git fetch origin "$BR"  # FETCH_HEAD is per worktree
git checkout --detach FETCH_HEAD
PY=~/quantum/.venv/bin/python
$PY -c "import qiskit_ibm_transpiler, qiskit; print('transpiler', qiskit_ibm_transpiler.__version__, 'qiskit', qiskit.__version__)"
$PY -m pytest -q experiments/e12-ai-transpiler-bench -p no:cacheprovider
$PY experiments/e12-ai-transpiler-bench/run.py --seeds 3
git checkout -B "$BR"
git add results/e12/transpiler-bench-v2.json
git commit -m "E12 v2 results (native basis, referee) from Chuck's PC" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
for i in 1 2 3 4; do git push origin "HEAD:$BR" && break; sleep $((i*5)); done
echo E12V2_DONE
