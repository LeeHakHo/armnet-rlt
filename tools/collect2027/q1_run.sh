#!/usr/bin/env bash
# usage: systemd-run --user --unit q1eval ... tools/collect2027/q1_run.sh
# Runs q1_eval.sh on cell-01 and cell-03 as Slurm jobs, each after that cell's DSRL day
# job (state/job-c27-dsrl-<c>-day) ends, and resubmits a job that stops early.
C27=/scr/hyeonhoo/code/armnet-rlt/tools/collect2027 S=$C27/state L=$C27/logs
log() { echo "[q1_run $(date -u +%m-%d\ %H:%M:%S)] $*"; }
worker() {  # <cell>
  local c=c${1#cell-} try job dep
  for try in $(seq 10); do
    [ -f "$S/STOP-Q1" ] && return
    dep=""; [ "$try" = 1 ] && [ -f "$S/job-c27-dsrl-$c-day" ] && dep="--dependency=afterany:$(cat "$S/job-c27-dsrl-$c-day")"
    job=$(sbatch --parsable --qos=scavenger --no-requeue $dep --job-name=q1-$c --gres=gpu:1 --cpus-per-task=4 --mem=48G \
      --time=2-00:00:00 --output=$L/q1-$c.%j.log --wrap "export CELL=$1; $C27/q1_eval.sh") || { sleep 300; continue; }
    log "$1 try $try: job $job $dep"
    while squeue -h -j "$job" 2>/dev/null | grep -q .; do sleep 60; done
    sleep 10
    log "$1 job $job: $(sacct -j "$job" -X -n -o State | head -1 | tr -d ' ')"
    grep -q "all Q1 evaluations done" "$L"/q1-$c.*.log 2>/dev/null && return
    sleep 120
  done
}
worker cell-01 &
worker cell-03 &
wait
log "done"
