#!/usr/bin/env bash
# E5c queue (16 Dec 2026): why the distance-7 correlated-base model never flips, and the triage-target follow-up.
# Runs on Chuck's PC in WSL (RTX 4060 Ti, Ryzen 7 7700). Start detached from the worktree root:
#   setsid nohup bash experiments/e05-honest-small-decoder/scripts/e5c-queue.sh > /dev/null 2>&1 < /dev/null &
# Status: results/e05/logs/e5c-status.txt. Logs: results/e05/logs/e5c-*.log. Every step commits and pushes to BRANCH.
# Rerunning skips steps already marked DONE in the status file.
set -u
if [ -z "${QUEUE_ROOT:-}" ]; then  # run from a copy: git pulls between steps may rewrite this file
  QUEUE_ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
  cp "$0" /tmp/e5c-queue.sh
  QUEUE_ROOT=$QUEUE_ROOT exec bash /tmp/e5c-queue.sh "$@"
fi
cd "$QUEUE_ROOT"
BRANCH=${BRANCH:-claude/project-thread-7bgc6w}
PY=${PY:-"$QUEUE_ROOT/.venv/bin/python"}
W=${W:-13}                     # Tesseract workers (leave cores for the GPU job's data path)
LABELS=${LABELS:-4000000}
LOGS=results/e05/logs; mkdir -p "$LOGS"
ST=$LOGS/e5c-status.txt; touch "$ST"
E=experiments/e05-honest-small-decoder
M=results/e05/models
D7C=$M/d7-r7-p0.003-z-30000000-corrbase-packed-w5-e4-b4096-lr0.002-w32-model-s0.pt
D7P30=$M/d7-r7-p0.003-z-30000000-packed-w5-e4-b4096-lr0.002-w32-model-s0.pt
D7CTL=$M/d7-r7-p0.003-z-30000000-packed-w5-e4-b4096-lr0.002-w32-shuffled_control-s0.pt
D7P60=$M/d7-r7-p0.003-z-60000000-packed-w5-e4-b4096-lr0.002-w32-model-s0.pt
D5P100=$M/d5-r5-p0.003-z-100000000-packed-w5-e4-b4096-lr0.002-w32-model-s0.pt
D5C10=$M/d5-r5-p0.003-z-10000000-corrbase-packed-w5c-e4-b4096-lr0.002-w32-model-s0.pt
D7P100=$M/d7-r7-p0.003-z-100000000-packed-w5c-e4-b4096-lr0.002-w32-model-s0.pt

note() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ST"; }
push() {
  git add -A results/e05 results/ledger.jsonl >/dev/null 2>&1
  git -c user.name="E5c queue" -c user.email="noreply@anthropic.com" commit -q -m "E5c queue: $1" >/dev/null 2>&1 || return 0
  for k in 1 2 3 4; do
    git pull -q --no-rebase --no-edit origin "$BRANCH" >/dev/null 2>&1
    git push -q origin "HEAD:$BRANCH" >/dev/null 2>&1 && return 0
    sleep $((k * 15))
  done
  note "push failed after $1 (committed locally)"
}
step() {  # step NAME CMD...   (skips if already DONE)
  local name=$1; shift
  if grep -q " DONE $name\$" "$ST"; then echo "skip $name"; return 0; fi
  note "START $name"
  local t0=$SECONDS
  "$@" > "$LOGS/e5c-$name.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then note "DONE $name"; else note "FAIL $name rc=$rc after $(( (SECONDS - t0) / 60 )) min"; fi
  push "$name rc=$rc"
  return $rc
}

note "queue start at $(git rev-parse --short HEAD) workers=$W labels=$LABELS"
# 1. smoke test of the new scripts on tiny inputs (catches bugs before hours of compute)
step smoke bash -c "$PY $E/diag.py $D7C --test-shots 20000 --train-sample 20000 --tess-workers $W --label smoke && \
  $PY $E/train_triage.py labels --label-shots 3000 --workers $W && \
  $PY $E/train_triage.py train --label-shots 3000 --test-shots 20000 --epochs 1 --tag smoke --workers $W" || { note "smoke failed: stopping"; exit 1; }
rm -f .data/triage/labels-*-3000.npz .data/triage/tess-partial-*-20000.npz
# 2. diagnosis of the saved distance-7 models (and the distance-5 100M model as a positive reference)
step diag_d7 $PY $E/diag.py $D7C $D7P30 $D7P60 $D7CTL $D5P100 --tess-workers $W --label d7
# 3. retrain the distance-5 correlated-base 10M model (the 6 Dec CPU run saved no weights) and diagnose it
step d5_corr $PY $E/train.py --distance 5 --base correlated --train-shots 10000000 --test-shots 2000000 --epochs 4 \
  --batch 4096 --packed --seeds 0 --control-seeds --save-models --label w5c
[ -f "$D5C10" ] && step diag_d5corr $PY $E/diag.py $D5C10 --tess-workers $W --label d5corr
# 4. GPU: distance 7, plain base, 100M shots (open question: too few positives at 60M?) runs in the background
#    while the CPU makes Tesseract labels for the triage-target model.
( step d7_100m $PY $E/train.py --distance 7 --train-shots 100000000 --test-shots 2000000 --epochs 4 --batch 4096 --packed \
    --seeds 0 --control-seeds --save-models --label w5c ) &
BG=$!
step labels $PY $E/train_triage.py labels --label-shots "$LABELS" --workers "$W"
# 5. triage-target model: fine-tuned from the d7 correlated-base model, and from scratch
step triage_train $PY $E/train_triage.py train --label-shots "$LABELS" --workers "$W" --save-models --tag v1
wait $BG
[ -f "$D7P100" ] && step diag_d7_100m $PY $E/diag.py $D7P100 --tess-workers $W --label d7-100m
note "queue finished"
push "queue finished"
