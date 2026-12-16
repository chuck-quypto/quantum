#!/usr/bin/env bash
# E5c queue 2 (16 Dec 2026): confirm the distance-7 triage result on fresh test shots and with a second seed.
# Waits for any running train_triage.py / train.py to exit (GPU steps run one at a time on the 8 GB card).
# Start from the worktree root:
#   setsid nohup bash experiments/e05-honest-small-decoder/scripts/e5c-queue2.sh > /dev/null 2>&1 < /dev/null &
set -u
if [ -z "${QUEUE_ROOT:-}" ]; then
  QUEUE_ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
  cp "$0" /tmp/e5c-queue2.sh
  QUEUE_ROOT=$QUEUE_ROOT exec bash /tmp/e5c-queue2.sh "$@"
fi
cd "$QUEUE_ROOT"
BRANCH=${BRANCH:-claude/project-thread-7bgc6w}
REMOTE=${REMOTE:-origin}
PY=${PY:-"$QUEUE_ROOT/.venv/bin/python"}
W=${W:-14}
LOGS=results/e05/logs; mkdir -p "$LOGS"
ST=$LOGS/e5c-status.txt; touch "$ST"
E=experiments/e05-honest-small-decoder
M=results/e05/models
D7C=$M/d7-r7-p0.003-z-30000000-corrbase-packed-w5-e4-b4096-lr0.002-w32-model-s0.pt
D7P60=$M/d7-r7-p0.003-z-60000000-packed-w5-e4-b4096-lr0.002-w32-model-s0.pt
D7P100=$M/d7-r7-p0.003-z-100000000-packed-w5c-e4-b4096-lr0.002-w32-model-s0.pt
D7P60S1=$M/d7-r7-p0.003-z-60000000-packed-w5c-e4-b4096-lr0.002-w32-model-s1.pt
D5P100=$M/d5-r5-p0.003-z-100000000-packed-w5-e4-b4096-lr0.002-w32-model-s0.pt
D5C10=$M/d5-r5-p0.003-z-10000000-corrbase-packed-w5c-e4-b4096-lr0.002-w32-model-s0.pt
note() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ST"; }
push() {
  git add -A results/e05 results/ledger.jsonl >/dev/null 2>&1
  git -c user.name="E5c queue" -c user.email="noreply@anthropic.com" commit -q -m "E5c queue2: $1" >/dev/null 2>&1 || return 0
  for k in 1 2 3 4; do
    git pull -q --no-rebase --no-edit "$REMOTE" "$BRANCH" >/dev/null 2>&1
    git push -q "$REMOTE" "HEAD:$BRANCH" >/dev/null 2>&1 && return 0
    sleep $((k * 15))
  done
  note "queue2 push failed after $1 (committed locally)"
}
step() {
  local name=$1; shift
  if grep -q " DONE $name\$" "$ST"; then echo "skip $name"; return 0; fi
  note "START $name"
  "$@" > "$LOGS/e5c-$name.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then note "DONE $name"; else note "FAIL $name rc=$rc"; fi
  push "$name rc=$rc"
}
while pgrep -f "e05-honest-small-decoder/(train_triage|train)\.py" >/dev/null; do sleep 60; done
note "queue2 start at $(git rev-parse --short HEAD)"
# 1. the same models on 2M fresh test shots (seed 5000), never used before: is the triage gain real or tuned to seed 2000?
step fresh_s5000 $PY $E/diag.py $D7P100 $D7P60 $D7C $D5P100 $D5C10 --test-seed 5000 --tess-workers "$W" --label fresh-s5000
# 2. second training seed at distance 7, 60M shots (about 2.7 h): seed-to-seed spread of the triage gain
step d7_60m_s1 $PY $E/train.py --distance 7 --train-shots 60000000 --test-shots 2000000 --epochs 4 --batch 4096 --packed \
  --seeds 1 --control-seeds --save-models --label w5c
[ -f "$D7P60S1" ] && step diag_d7_60m_s1 $PY $E/diag.py $D7P60S1 --tess-workers "$W" --label d7-60m-s1
[ -f "$D7P60S1" ] && step diag_d7_60m_s1_fresh $PY $E/diag.py $D7P60S1 --test-seed 5000 --tess-workers "$W" --label d7-60m-s1-fresh-s5000
note "queue2 finished"
push "queue2 finished"
