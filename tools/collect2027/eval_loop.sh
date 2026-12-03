#!/usr/bin/env bash
# usage: CELL=<cell> sbatch ... eval_loop.sh
# Evaluates every checkpoint of the collection runs (state/runs.txt) on CELL, once by day
# (06-18 Europe/London) and once by night, 60 ID + 60 OOD rollouts with scene seed 2027.
# Each (checkpoint, window, level) is one task of about an hour; a task starts only in
# its own window with at least an hour of it left. Results:
# experiment-data/eval/e27-<run>-ep<N>-<c01|c03>-<day|night>/results.jsonl.
# Exits when no task is left and both cells finished training (state/train-done-*),
# or when state/STOP exists.
set -uo pipefail
. /scr/hyeonhoo/code/armnet-rlt/tools/collect2027/env.sh
DATA=/scr/hyeonhoo/code/armnet-rlt/experiment-data
CK=$DATA/tasks/pi05_rlt_busybox_multitask_singlearm_minmax/rlt_checkpoints
S=$C27/state
SHORT=c${CELL#cell-}
cd "$W"
log() { echo "[eval_loop $CELL $(date -u +%m-%d\ %H:%M:%S)] $*"; }

window() { local h; h=$(TZ=Europe/London date +%-H); [ "$h" -ge 6 ] && [ "$h" -lt 18 ] && echo day || echo night; }
minutes_left() {  # minutes until the current window ends
  local h m; h=$(TZ=Europe/London date +%-H); m=$(TZ=Europe/London date +%-M)
  local now=$((h * 60 + m)) end
  if [ "$h" -ge 6 ] && [ "$h" -lt 18 ]; then end=$((18 * 60)); elif [ "$h" -ge 18 ]; then end=$((30 * 60)); else end=$((6 * 60)); fi
  echo $((end - now))
}
# Done, or given up after three failed attempts (state/fail-<label>-<level>).
done_task() {  # <label> <level>
  grep -q "\"condition\": \"$2\"" "$DATA/eval/$1/results.jsonl" 2>/dev/null && return 0
  [ "$(cat "$S/fail-$1-$2" 2>/dev/null || echo 0)" -ge 3 ]
}
# Prints "run mark ckpt label level" for every unfinished task in window $1.
pending() {
  local cell alg run mark ckpt w level label
  [ -f "$S/runs.txt" ] || return 0
  while read -r cell alg run; do
    [ -f "$DATA/logs/$run/checkpoints.txt" ] || continue
    while read -r mark ckpt; do
      for w in $1; do
        label=e27-$run-ep$mark-$SHORT-$w
        for level in id ood; do
          done_task "$label" "$level" || echo "$run $mark $ckpt $label $level $w"
        done
      done
    done < "$DATA/logs/$run/checkpoints.txt"
  done < "$S/runs.txt"
}

while [ ! -f "$S/STOP" ]; do
  w=$(window)
  task=$(pending "$w" | head -1)
  if [ -z "$task" ]; then
    if [ -z "$(pending "day night" | head -1)" ] && [ -f "$S/train-done-cell-01" ] && [ -f "$S/train-done-cell-03" ]; then
      log "all evaluations done"; exit 0
    fi
    sleep 600; continue
  fi
  if [ "$(minutes_left)" -lt 60 ]; then sleep 300; continue; fi
  read -r run mark ckpt label level _ <<< "$task"
  case "$run" in
    *-dit-*) target=$ckpt; step=() ;;
    *)
      st=$(python3 -c 'import json,sys
for l in open(sys.argv[1]):
    r = json.loads(l)
    if r["episodes"] == int(sys.argv[2]): print(r["step"])' "$CK/$run/episode_checkpoints.jsonl" "$mark" | head -1)
      [ -n "$st" ] || { log "no step for $run at $mark; giving up on $label $level"; echo 3 > "$S/fail-$label-$level"; continue; }
      target=$run; step=(--step "$st") ;;
  esac
  log "$label $level ($w, $(minutes_left) min left): $target ${step[*]}"
  EVAL_SEEDS=2027 EVAL_ID_ROLLOUTS=60 EVAL_OOD_ROLLOUTS=60 EVAL_LEVELS=$level \
    scripts/eval.sh "$target" "${step[@]}" --label "$label" >> "$C27/logs/eval-$CELL.log" 2>&1
  status=$?
  if ! done_task "$label" "$level"; then
    f=$(( $(cat "$S/fail-$label-$level" 2>/dev/null || echo 0) + 1 )); echo $f > "$S/fail-$label-$level"
    log "$label $level did not finish (exit $status, attempt $f of 3); pausing 10 minutes"; sleep 600
  fi
done
log "STOP file found"
