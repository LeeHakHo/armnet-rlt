#!/usr/bin/env bash
# usage: docs/migration/copy_data.sh <dest> [--go]
#   <dest>: rsync target that replaces /scr/hyeonhoo/code, e.g. user@host:/data/code or /mnt/new/code
#   Without --go it is a dry run (lists what would be copied).
# Copies the RSS 2027 experiment files (docs/migration/FILES.md) with the same layout under <dest>.
# Leaves out .env, .git, .venv and TLS certs; those are set up again on the new machine.
set -euo pipefail
[ $# -ge 1 ] || { sed -n 2,6p "$0"; exit 1; }
DEST=$1; GO=${2:-}
SRC=/scr/hyeonhoo/code
T=armnet-rlt/experiment-data/tasks/pi05_rlt_busybox_multitask_singlearm_minmax
DRY=(--dry-run); [ "$GO" = --go ] && DRY=()

PATHS=(
  # code (also goes to GitHub; copied here so nothing is lost if the branch is late)
  armnet-rlt-collect/src armnet-rlt-collect/scripts armnet-rlt-collect/tests armnet-rlt-collect/plugins
  armnet-rlt-collect/third_party armnet-rlt-collect/pyproject.toml armnet-rlt-collect/uv.lock
  armnet-rlt-collect/Dockerfile.actor armnet-rlt-collect/.dockerignore armnet-rlt-collect/.env.example
  armnet-rlt-collect/.gitignore armnet-rlt-collect/README.md armnet-rlt-collect/LICENSE
  # pi0.5 base with the RL token, served by the policy server (5.3G)
  armnet-rlt-collect/checkpoints/pi05_rltoken
  # pipeline scripts, settings, state, logs
  armnet-rlt/tools/collect2027 armnet-rlt/tools/paper-runs-env.sh
  armnet-rlt/recovered/tools/collect2027
  # DiT base (5.3G) and its RL token
  armnet-rlt/experiment-data/dit/demo-multi_task_dit-s20000 armnet-rlt/experiment-data/rl_token/dit-s20000
  # c27 runs (19G) and frozen actors (1.5G)
  $T/rlt_checkpoints/c27-dsrl-c01 $T/rlt_checkpoints/c27-dsrl-c03
  $T/rlt_checkpoints/c27-dsrl-c01-day $T/rlt_checkpoints/c27-dsrl-c03-day
  $T/frozen
  # Q1 results and run logs
  armnet-rlt/experiment-data/eval/q1-day-novideo armnet-rlt/experiment-data/eval/q1-dit-base-c01-day
  armnet-rlt/experiment-data/eval/q1-dit-base-c01-night armnet-rlt/experiment-data/eval/q1-dit-base-c03-day
  armnet-rlt/experiment-data/eval/q1-dit-base-c03-night armnet-rlt/experiment-data/eval/q1-dsrl-c01-ep100-c03-night
  armnet-rlt/experiment-data/eval/q1-dsrl-c03-day-ep100-c01-night armnet-rlt/experiment-data/eval/q1-dsrl-c03-day-ep100-c03-night
  armnet-rlt/experiment-data/eval/q1-dsrl-c03-ep800-c01-day armnet-rlt/experiment-data/eval/q1-dsrl-c03-ep800-c03-day
  armnet-rlt/experiment-data/eval/q1-pi05-base-broken
  armnet-rlt/experiment-data/logs/c27-dsrl-c01 armnet-rlt/experiment-data/logs/c27-dsrl-c03
  armnet-rlt/experiment-data/logs/c27-dsrl-c01-day armnet-rlt/experiment-data/logs/c27-dsrl-c03-day
  # paper, results, overview
  armnet-rlt/paper armnet-rlt/docs/experiment_overview.md armnet-rlt/docs/results_1201_1203.md
  armnet-rlt/docs/press-frame.patch armnet-rlt/docs/migration
)
missing=0
for p in "${PATHS[@]}"; do [ -e "$SRC/$p" ] || { echo "missing: $p"; missing=1; }; done
[ $missing = 0 ] || { echo "fix the list first"; exit 1; }
cd "$SRC"
rsync -aHR --info=progress2,stats1 "${DRY[@]}" --exclude .env --exclude .venv --exclude .git \
  --exclude __pycache__ --exclude .pytest_cache "${PATHS[@]/#/./}" "$DEST/"
[ "$GO" = --go ] || echo "dry run; add --go to copy"
