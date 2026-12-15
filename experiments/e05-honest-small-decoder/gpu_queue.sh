#!/usr/bin/env bash
# W5 GPU filler queue (direction review, 15 Dec 2026, section 5), run on the RTX 4060 Ti in WSL.
# Start detached:  setsid nohup bash experiments/e05-honest-small-decoder/gpu_queue.sh > /dev/null 2>&1 &
# Each step writes results/e05/<name>.json (partial after every model) and is committed and pushed to BRANCH.
# Status: results/e05/logs/queue-status.txt (one line per step start/end). Logs: results/e05/logs/queue-*.log
set -uo pipefail
BRANCH=${BRANCH:-claude/project-thread-8sza9a}
if [ -z "${QUEUE_ROOT:-}" ]; then  # run from a copy: git pulls between steps may rewrite this file, and bash reads scripts lazily
  QUEUE_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
  cp "$0" /tmp/e05-gpu-queue.sh
  QUEUE_ROOT=$QUEUE_ROOT exec bash /tmp/e05-gpu-queue.sh "$@"
fi
cd "$QUEUE_ROOT"
ROOT=$(pwd)
PY=${PY:-"$ROOT/.venv/bin/python"}
LOGS=results/e05/logs; mkdir -p "$LOGS"
STATUS=$LOGS/queue-status.txt
TRAIN="$PY experiments/e05-honest-small-decoder/train.py"
STEPS=${STEPS:-"d5_100m d3_x d3_p002 d7_bench d7_30m"}
if [ -n "${WAIT_PID:-}" ]; then  # start only after an earlier queue process has exited
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi

note() { echo "$(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }

push() {  # commit results and push; never fatal
  git add -A results/e05 results/ledger.jsonl >/dev/null 2>&1
  git -c user.name="E5 GPU queue" -c user.email="noreply@anthropic.com" commit -q -m "E5 GPU queue: $1" >/dev/null 2>&1 || return 0
  for k in 1 2 3 4; do
    git pull -q --no-rebase --no-edit origin "$BRANCH" >/dev/null 2>&1
    git push -q origin "HEAD:$BRANCH" >/dev/null 2>&1 && return 0
    sleep $((k * 15))
  done
  note "push failed after step $1 (results are committed locally)"
}

run() {  # run <step> <args...>
  local step=$1; shift
  local log="$LOGS/queue-$step.log"
  note "start $step: $*"
  local t0=$SECONDS
  $TRAIN "$@" > "$log" 2>&1
  local rc=$?
  note "end $step rc=$rc after $(( (SECONDS - t0) / 60 )) min"
  push "$step rc=$rc"
  return $rc
}

D7_BATCH=4096
for step in $STEPS; do
  case $step in
    d5_100m)  # 100M-shot distance-5 checkpoint for the triage thread (~1.8 h)
      run d5_100m --distance 5 --train-shots 100000000 --test-shots 2000000 --epochs 4 --batch 4096 --packed \
        --seeds 0 --control-seeds --save-models --label w5 ;;
    d3_x)     # distance 3, X basis, three seeds plus control
      run d3_x --distance 3 --basis x --train-shots 10000000 --test-shots 2000000 --epochs 4 --batch 4096 --packed \
        --seeds 0 1 2 --control-seeds 0 --save-models --label w5 ;;
    d3_p002)  # distance 3, p = 0.002, three seeds plus control
      run d3_p002 --distance 3 --p 0.002 --train-shots 10000000 --test-shots 2000000 --epochs 4 --batch 4096 --packed \
        --seeds 0 1 2 --control-seeds 0 --save-models --label w5 ;;
    d7_bench) # time 300k shots to estimate the 30M run; fall back to a smaller batch if 4096 does not fit in 8 GB
      if ! run d7_bench --distance 7 --train-shots 300000 --test-shots 200000 --epochs 4 --batch 4096 --packed \
             --seeds 0 --control-seeds --label w5-bench; then
        D7_BATCH=2048
        run d7_bench_b2048 --distance 7 --train-shots 300000 --test-shots 200000 --epochs 4 --batch 2048 --packed \
          --seeds 0 --control-seeds --label w5-bench-b2048
      fi
      note "d7 batch $D7_BATCH; estimate for 30M = 100 x the bench train_seconds (see queue-d7_bench*.log)" ;;
    d7_30m)   # distance 7, 30M shots, seed 0 then its shuffled control, against matching and correlated matching
      run d7_30m --distance 7 --train-shots 30000000 --test-shots 2000000 --epochs 4 --batch $D7_BATCH --packed \
        --seeds 0 --control-seeds 0 --save-models --label w5 ;;
    d7_60m)   # follow-on data point: distance 7, 60M shots, seed 0 only (no control; the 30M control covers the method)
      run d7_60m --distance 7 --train-shots 60000000 --test-shots 2000000 --epochs 4 --batch $D7_BATCH --packed \
        --seeds 0 --control-seeds --save-models --label w5 ;;
    d3_z)     # seeded rerun of the 4 Dec distance-3 headline (Z basis, p = 0.003), three seeds plus control
      run d3_z --distance 3 --train-shots 10000000 --test-shots 2000000 --epochs 4 --batch 4096 --packed \
        --seeds 0 1 2 --control-seeds 0 --save-models --label w5 ;;
    d5_10m)   # seeded rerun of the 4 Dec distance-5 10M point, seed 0 plus control
      run d5_10m --distance 5 --train-shots 10000000 --test-shots 2000000 --epochs 4 --batch 4096 --packed \
        --seeds 0 --control-seeds 0 --save-models --label w5 ;;
    d7_corr)  # distance 7 built on correlated matching, 30M shots, seed 0 (a control follows only if it flips anything)
      run d7_corr --distance 7 --base correlated --train-shots 30000000 --test-shots 2000000 --epochs 4 --batch $D7_BATCH --packed \
        --seeds 0 --control-seeds --save-models --label w5 ;;
    *) note "unknown step $step" ;;
  esac
done
note "queue finished"
push "queue finished"
