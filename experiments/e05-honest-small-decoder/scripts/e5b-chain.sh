#!/usr/bin/env bash
# E5b decoder triage chain for the Ubuntu CPU box. Launch with:
#   setsid nohup bash experiments/e05-honest-small-decoder/scripts/e5b-chain.sh > ~/e5b-chain.out 2>&1 < /dev/null &
# Each finished step writes a line to ~/e5b-status.txt and pushes its result JSON to the current branch.
# Rerunning skips finished steps (status file) and reuses cached decodes in .data/triage/.
set -u
cd ~/quantum
PY=$HOME/quantum/.venv/bin/python   # never uv run / uv sync on this box: it replaces the ROCm torch
W=${W:-20}
BR=$(git rev-parse --abbrev-ref HEAD)
LOG=results/e05/logs; mkdir -p "$LOG"
ST=~/e5b-status.txt; touch "$ST"
WILLOW=${WILLOW:-$HOME/data/willow}
note() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ST"; }
push() {
  git add results/e05/triage-*.json results/e05/*baselines*.json results/ledger.jsonl "$LOG"/e5b-*.log 2>/dev/null
  git commit -qm "E5b: $1 results (Ubuntu CPU)" || return 0
  [ "${NOPUSH:-0}" = 1 ] && { note "committed $1 locally (NOPUSH)"; return 0; }
  for i in 1 2 3 4; do git pull -q --rebase origin "$BR" && git push -q origin "HEAD:$BR" && return 0; sleep $((i * 15)); done
  note "PUSH FAILED after $1"
}
step() {  # step NAME CMD...
  local name=$1; shift
  if grep -q " DONE $name\$" "$ST"; then echo "skip $name"; return 0; fi
  note "START $name"
  ( cd experiments/e05-honest-small-decoder && "$@" ) > "$LOG/e5b-$name.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then note "DONE $name"; push "$name"; else note "FAIL $name rc=$rc (see $LOG/e5b-$name.log)"; fi
}
fetch_willow() {
  mkdir -p "$WILLOW" && cd "$WILLOW" || return 1
  if [ ! -f .done ]; then
    curl -sSfL -C - -o willow.zip "https://zenodo.org/records/13273331/files/google_105Q_surface_code_d3_d5_d7.zip?download=1" || return 1
    unzip -oq willow.zip '*d5_at_q4_7/Z/r10/*' '*d7_at_q6_7/Z/r10/*' && touch .done
  fi
}

note "chain start on $BR at $(git rev-parse --short HEAD), workers=$W"
( fetch_willow > ~/e5b-willow-fetch.log 2>&1 && echo "$(date -u +%FT%TZ) DONE willow-fetch" >> "$ST" || echo "$(date -u +%FT%TZ) FAIL willow-fetch" >> "$ST" ) &
FETCH=$!

step d5-free     $PY triage.py --distance 5 --test-shots 2000000 --workers "$W"
step d5-learn10M $PY triage.py --distance 5 --test-shots 2000000 --workers "$W" --learn 10000000 --label learn10M
wait $FETCH
D5=$(dirname "$(find "$WILLOW" -path '*d5_at_q4_7/Z/r10/*' -name 'detection_events.b8' | head -1)")
D7=$(dirname "$(find "$WILLOW" -path '*d7_at_q6_7/Z/r10/*' -name 'detection_events.b8' | head -1)")
[ -d "$D5" ] && step willow-d5 $PY triage.py --willow "$D5" --workers "$W" || note "SKIP willow-d5 (no data)"
[ -d "$D7" ] && step willow-d7 $PY triage.py --willow "$D7" --workers "$W" || note "SKIP willow-d7 (no data)"
step d7-free     $PY triage.py --distance 7 --test-shots 2000000 --workers "$W"
step d7-bm       $PY baselines.py --distance 7 --test-shots 2000000 --workers "$W" --decoders matching correlated_matching belief_matching
note "chain end"
