#!/bin/bash
# Tops up c27-dsrl-c01-day by 112 day episodes (to 800) after cell-01's Q1 evaluations,
# replacing the 100 episodes whose videos were lost (train_600).
C27=/scr/hyeonhoo/code/armnet-rlt/tools/collect2027 S=$C27/state L=$C27/logs
log() { echo "[topup $(date -u +'%m-%d %H:%M:%S')] $*"; }
window() { local h; h=$(TZ=Europe/London date +%-H); [ "$h" -ge 6 ] && [ "$h" -lt 18 ] && echo day || echo night; }
mins_left() { local h m; h=$(TZ=Europe/London date +%-H); m=$(TZ=Europe/London date +%-M); echo $(( (18 - h) * 60 - m )); }
RUN=c27-dsrl-c01-day
until grep -q "all Q1 evaluations done" "$L/q1-cell-01.log" 2>/dev/null && ! squeue -u hyeonhoo -h -n q1-c01 | grep -q . \
      && [ "$(window)" = day ] && [ "$(mins_left)" -ge 150 ]; do sleep 60; done
job=$(sbatch --parsable --qos=scavenger --no-requeue --job-name="$RUN-topup" --gres=gpu:1 --cpus-per-task=8 --mem=120G \
  --time=04:00:00 --output="$L/$RUN-topup.%j.log" \
  --wrap "export CELL=cell-01; . $C27/env.sh; cd /scr/hyeonhoo/code/armnet-rlt-collect; scripts/run.sh dsrl --resume $RUN --seed 2027 --episodes 800 --steps 460000 --eval-every 100 --skip-eval")
log "submitted job $job"
while squeue -h -j "$job" | grep -q .; do sleep 60; done
log "job $job: $(sacct -j "$job" -X -n -o State | head -1 | tr -d ' '); bins $(python3 $C27/bins.py $RUN 282 day)"
