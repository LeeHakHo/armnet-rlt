#!/usr/bin/env bash
# Waits until both cells have been free for 30 minutes (four checks 10 minutes apart),
# shoots rails 0.65/0.7/0.75 on both cells with the collect2027 camera aim, runs
# aimcheck.py, then restarts the collect2027 pipeline.
C27=/scr/hyeonhoo/code/armnet-rlt/tools/collect2027; W=/scr/hyeonhoo/code/armnet-rlt-collect; L=$C27/logs
log() { echo "[aimcheck $(date -u +%m-%d\ %H:%M:%S)] $*"; }
both_free() {
  (export CELL=cell-01; . "$C27/env.sh"; cd "$W"; . scripts/lib.sh; actor_common
   CELL=cell-01 cell_free && CELL=cell-03 cell_free) > /dev/null 2>&1
}
log "waiting until both cells are free for 30 minutes"
n=0
while [ $n -lt 4 ]; do
  if both_free; then n=$((n + 1)); else n=0; fi
  [ $n -lt 4 ] && sleep 600
done
D=$(date -u +%Y%m%d%H%M)
log "both cells free; shooting ($D)"
for c in 01 03; do
  echo AutoRLBench/c27_aimchk_c${c}_$D > $C27/state/aimcheck.c$c
  sbatch --parsable --qos=scavenger --no-requeue --job-name=aimchk-c$c --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=4:00:00 \
    --output=$L/aimchk-c$c-$D.log --wrap "export CELL=cell-$c; . $C27/env.sh; cd \$W; RAILS='0.65 0.7 0.75' REPO=AutoRLBench/c27_aimchk_c${c}_$D $C27/shot.sh"
done
sleep 30
while squeue -h -u hyeonhoo -n aimchk-c01,aimchk-c03 | grep -q .; do sleep 60; done
log "shots: $(sacct -n -X -o JobName,State -S now-6hours | grep aimchk | tail -2 | tr -s ' ' | tr '\n' ';')"
(export CELL=cell-01; . $C27/env.sh; cd $C27; /scr/hyeonhoo/code/armnet-rlt/tools/venv-openpi/bin/python aimcheck.py $(cat $C27/state/aimcheck.c01) $(cat $C27/state/aimcheck.c03) "0.65 0.7 0.75") > $L/aimcheck.log 2>&1
echo "aimcheck exit $?" >> $L/aimcheck.log
cd /scr/hyeonhoo/code/armnet-rlt
systemd-run --user --unit collect2027 --working-directory=/scr/hyeonhoo/code/armnet-rlt -E PATH="$PATH" -E HOME="$HOME" -E USER=hyeonhoo bash -c 'tools/collect2027/pipeline.sh >> tools/collect2027/logs/pipeline.log 2>&1'
log "pipeline restarted"
