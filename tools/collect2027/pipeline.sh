#!/usr/bin/env bash
# usage: systemd-run --user --unit collect2027 --working-directory=/scr/hyeonhoo/code/armnet-rlt -E PATH="$PATH" -E HOME="$HOME" -E USER=hyeonhoo bash -c 'tools/collect2027/pipeline.sh >> tools/collect2027/logs/pipeline.log 2>&1'
# Collection runs for the RSS 2027 dataset, on cell-01 and cell-03 at once.
# Needs state/align.done and state/align.env (camera aim, rail) from the alignment shots.
# Per cell, one run per London window (day 06-18, night 18-06), in this order:
#   DSRL night, DSRL day, RLT night, RLT day, DiT night, DiT day.
# Each run starts from the base policy when its window starts (seed 2027, sparse reward,
# checkpoint every 100 episodes) and ends at the window's end, at the first checkpoint
# after its window holds 250 successes and 250 failures, or at MAX_EPISODES (1000).
# A preempted run resumes from its last checkpoint (DiT restarts as <run>-q<try>).
# Run ids: c27-<alg>-<c01|c03>-<day|night>; DSRL night is c27-dsrl-<c01|c03>.
# After a cell's six runs, eval_loop.sh evaluates every checkpoint by day and by night.
# touch state/STOP to stop starting anything new.
set -u
C27=/scr/hyeonhoo/code/armnet-rlt/tools/collect2027
W=/scr/hyeonhoo/code/armnet-rlt-collect
DATA=/scr/hyeonhoo/code/armnet-rlt/experiment-data
CK=$DATA/tasks/pi05_rlt_busybox_multitask_singlearm_minmax/rlt_checkpoints
DIT=$DATA/dit/demo-multi_task_dit-s20000/checkpoints/last/pretrained_model
S=$C27/state L=$C27/logs
MAX_EPISODES=${MAX_EPISODES:-1000}
mkdir -p "$S" "$L"
log() { echo "[collect2027 $(date -u +%m-%d\ %H:%M:%S)] $*"; }
stopped() { [ -f "$S/STOP" ]; }
[ -f "$S/align.done" ] || { log "no state/align.done; run the alignment shots first"; exit 1; }

window() { local h; h=$(TZ=Europe/London date +%-H); [ "$h" -ge 6 ] && [ "$h" -lt 18 ] && echo day || echo night; }
# Epoch seconds at which the current window ends.
window_end() {
  local h; h=$(TZ=Europe/London date +%-H)
  if [ "$h" -ge 6 ] && [ "$h" -lt 18 ]; then TZ=Europe/London date -d "today 18:00" +%s
  elif [ "$h" -ge 18 ]; then TZ=Europe/London date -d "tomorrow 06:00" +%s
  else TZ=Europe/London date -d "today 06:00" +%s; fi
}
# Waits for a Slurm job to leave the queue; prints its final state.
wait_job() {
  while squeue -h -j "$1" 2>/dev/null | grep -q .; do sleep 60; done
  sleep 10
  sacct -j "$1" -X -n -o State | head -1 | tr -d ' '
}
# Submits a GPU job for <cell>; prints its id.
submit() {  # <name> <log> <cell> <command> [time limit, default 14:00:00]
  sbatch --parsable --qos=scavenger --no-requeue --job-name="$1" --gres=gpu:1 --cpus-per-task=8 --mem=120G \
    --time="${5:-14:00:00}" --output="$2" --wrap "export CELL=$3; . $C27/env.sh; cd $W; $4"
}
run_id() {  # <alg> <c01|c03> <window>
  if [ "$1" = dsrl ] && [ "$3" = night ]; then echo "c27-dsrl-$2"; else echo "c27-$1-$2-$3"; fi
}

# One window run on <cell>; called while <window> is the current window.
train() {  # <cell> <alg> <window>
  local cell=$1 alg=$2 w=$3 c=c${1#cell-} base run try job state start n0 full=0 end
  base=$(run_id "$alg" "$c" "$w") run=$base
  end=$(window_end)
  for try in 1 2 3 4 5 6; do
    stopped && return 1
    [ "$(date +%s)" -lt $((end - 1800)) ] || { log "$run: less than 30 minutes of the $w window left"; break; }
    grep -q " $run\$" "$S/runs.txt" 2>/dev/null || echo "$cell $alg $run" >> "$S/runs.txt"
    job=""
    # A job of this run already in the queue (pipeline restarted) is followed, not resubmitted.
    if [ -f "$S/job-$run" ] && squeue -h -j "$(cat "$S/job-$run")" 2>/dev/null | grep -q .; then
      job=$(cat "$S/job-$run"); log "$run: following job $job on $cell"
    else
      case "$alg" in
        dit) start="--run-id $run --model $DIT" ;;
        *) if ls "$CK/$run" 2>/dev/null | grep -q '^step_'; then start="--resume $run"; else start="--run-id $run"; fi ;;
      esac
      job=$(submit "$run" "$L/$run.%j.log" "$cell" "scripts/run.sh $alg $start --seed 2027 --episodes $MAX_EPISODES --eval-every 100 --skip-eval") \
        || { log "$run: submit failed"; sleep 300; continue; }
      echo "$job" > "$S/job-$run"
      log "$run try $try on $cell: job $job ($start), $w window ends $(date -u -d @$end +%H:%M) UTC"
    fi
    (wait_job "$job" > "$S/state-$run") &
    local waiter=$!
    n0=""
    while kill -0 $waiter 2>/dev/null; do
      sleep 60
      if [ "$(date +%s)" -ge "$end" ]; then
        log "$run: $w window over; stopping job $job"; scancel "$job"; full=1; wait $waiter; break
      fi
      # Stop at the first checkpoint after both bins of the window are full.
      if [ -z "$n0" ] && python3 "$C27/bins.py" "$run" 250 "$w" > "$S/bins-$run" 2>/dev/null; then
        n0=$(wc -l < "$DATA/logs/$run/checkpoints.txt" 2>/dev/null || echo 0)
        log "$run: $w bins full ($(cat "$S/bins-$run")); stopping after the next checkpoint"
      elif [ -n "$n0" ] && [ "$(wc -l < "$DATA/logs/$run/checkpoints.txt" 2>/dev/null || echo 0)" -gt "$n0" ]; then
        scancel "$job"; full=1
      fi
    done
    python3 "$C27/bins.py" "$run" > "$S/bins-$run"
    state=$(cat "$S/state-$run")
    log "$run: $state; bins (day s/f, night s/f, total) $(cat "$S/bins-$run")"
    [ "$full" = 1 ] && break
    case "$state" in
      *PREEMPTED*|*NODE_FAIL*|TIMEOUT) [ "$alg" = dit ] && run=$base-q$try; sleep 60; continue ;;
    esac
    [ "$state" = COMPLETED ] || log "$run ended $state; moving on"
    break
  done
  touch "$S/done-$base"
}
eval_worker() {  # <cell>
  local try job state
  for try in $(seq 30); do
    stopped && return
    job=$(submit "eval27-${1#cell-}" "$L/eval27-$1.%j.log" "$1" "$C27/eval_loop.sh" 3-00:00:00) || { sleep 300; continue; }
    state=$(wait_job "$job")
    log "eval loop $1: $state"
    grep -q "all evaluations done" "$L"/eval27-$1.*.log 2>/dev/null && return
    sleep 300
  done
}
cell_chain() {  # <cell>
  local alg w c=c${1#cell-}
  for alg in dsrl rlt dit; do
    for w in night day; do
      [ -f "$S/done-$(run_id "$alg" "$c" "$w")" ] && continue
      while [ "$(window)" != "$w" ]; do stopped && return; sleep 60; done
      train "$1" "$alg" "$w" || return
    done
  done
  touch "$S/train-done-$1"
  log "$1 training done"
  eval_worker "$1"
}
cell_chain cell-01 &
sleep 60
cell_chain cell-03 &
wait
log "pipeline finished"
