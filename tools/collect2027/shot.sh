#!/usr/bin/env bash
# usage: CELL=<cell> RAILS="0.6 0.7" REPO=<HF dataset> [AIM=<spec>] sbatch ... shot.sh
# One base-only 5 s episode per rail in RAILS, light 30, recorded to REPO, with the
# collect2027 camera settings (each cell's calibrated aim unless AIM is set).
set -euo pipefail
. /scr/hyeonhoo/code/armnet-rlt/tools/collect2027/env.sh
cd "$W"
. scripts/lib.sh
actor_common
CKPT=volume://rlt/frozen/pi05_rlt_busybox_multitask_singlearm_minmax/c01-rlt5k-20261122/step_007938/frozen_actor.pt
OUT=$C27/logs/shot-$(basename "$REPO")
mkdir -p "$OUT"
E=""
for r in $RAILS; do E="$E${E:+, }{\"condition\": \"rail-$r\", \"seed\": 2027, \"count\": 1, \"brightness\": 30, \"rail_ranges\": [[$r, $r]]}"; done
$OPENPI_BIN/rlt-local policy-server $GPU_ARG --config-name "$CONFIG" --checkpoint "$BASE_DIR" --prompt "$PROMPT" $POLICY_TUNNEL > "$OUT/policy-server.log" 2>&1 &
PS=$!
trap 'kill $PS 2>/dev/null; front_stop; stop_cell_job "$OUT/eval.log"' EXIT
wait_for $PS "$OUT/policy-server.log" "policy server" "policy server"
front_start "$OUT/front.log"
wait_cell
"${UVRUN[@]}" rlt-submit-eval "${ACTOR[@]}" --config-name "$CONFIG" --checkpoint-dir "$CELL_CHECKPOINT" \
  --frozen-rlt-checkpoint "$CKPT" --base-only --no-include-base --num-rollouts "$(echo $RAILS | wc -w)" --episode-timeout-s 5 --timeout-seconds 1800 \
  --armnet.variation-seed 2027 --action-noise-seed 2027 --eval-schedule "[$E]" $ID_ARGS ${AIM:+--armnet.camera-aim "$AIM"} \
  --record-dataset --record-dataset-repo-id "$REPO" > "$OUT/eval.log" 2>&1 || true
grep -q "RLT eval dataset uploaded" "$OUT/eval.log"
