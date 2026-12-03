#!/usr/bin/env bash
# usage: CELL=<cell> sbatch ... q1_eval.sh
# Q1 evaluations for Stage 1: every policy in state/q1_tasks.txt ("name target step|-")
# on CELL, once by day (06-18 Europe/London) and once by night, 30 ID + 30 OOD rollouts
# on scene seed 2027. A (policy, window) starts only in its window with at least 40
# minutes left. Results: experiment-data/eval/q1-<name>-<c01|c03>-<day|night>/results.jsonl.
# Exits when every task is done or given up (three failed attempts), or on state/STOP-Q1.
set -uo pipefail
. /scr/hyeonhoo/code/armnet-rlt/tools/collect2027/env.sh
DATA=/scr/hyeonhoo/code/armnet-rlt/experiment-data
S=$C27/state SHORT=c${CELL#cell-}
cd "$W"
log() { echo "[q1 $CELL $(date -u +%m-%d\ %H:%M:%S)] $*"; }
window() { local h; h=$(TZ=Europe/London date +%-H); [ "$h" -ge 6 ] && [ "$h" -lt 18 ] && echo day || echo night; }
minutes_left() {
  local h m; h=$(TZ=Europe/London date +%-H); m=$(TZ=Europe/London date +%-M)
  local now=$((10#$h * 60 + 10#$m)) end
  if [ "$h" -ge 6 ] && [ "$h" -lt 18 ]; then end=$((18 * 60)); elif [ "$h" -ge 18 ]; then end=$((30 * 60)); else end=$((6 * 60)); fi
  echo $((end - now))
}
done_task() {  # <label>
  local f=$DATA/eval/$1/results.jsonl
  { grep -q '"condition": "id"' "$f" 2>/dev/null && grep -q '"condition": "ood"' "$f" 2>/dev/null; } && return 0
  [ "$(cat "$S/q1-fail-$1" 2>/dev/null || echo 0)" -ge 3 ]
}
pending() {  # <windows>; prints "name target step label"
  local name target step w
  while read -r name target step; do
    for w in $1; do done_task "q1-$name-$SHORT-$w" || echo "$name $target $step q1-$name-$SHORT-$w"; done
  done < "$S/q1_tasks.txt"
}
while [ ! -f "$S/STOP-Q1" ]; do
  [ -z "$(pending "day night" | head -1)" ] && { log "all Q1 evaluations done"; exit 0; }
  task=$(pending "$(window)" | head -1)
  if [ -z "$task" ] || [ "$(minutes_left)" -lt 40 ]; then sleep 300; continue; fi
  read -r name target step label <<< "$task"
  args=("$target"); [ "$step" = - ] || args+=(--step "$step")
  log "$label ($(window), $(minutes_left) min left): ${args[*]}"
  EVAL_SEEDS=2027 EVAL_ID_ROLLOUTS=30 EVAL_OOD_ROLLOUTS=30 scripts/eval.sh "${args[@]}" --label "$label" >> "$C27/logs/q1-$CELL.log" 2>&1
  status=$?
  if ! done_task "$label"; then
    f=$(( $(cat "$S/q1-fail-$label" 2>/dev/null || echo 0) + 1 )); echo $f > "$S/q1-fail-$label"
    log "$label did not finish (exit $status, attempt $f of 3); pausing 5 minutes"; sleep 300
  fi
done
log "STOP-Q1 found"
