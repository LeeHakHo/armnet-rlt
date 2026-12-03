# Sourced by the collect2027 scripts: paper-run settings, run from the armnet-rlt-collect
# worktree (feat/collect-2027), with cell-01 on funnel node 1 and cell-03 on node 2.
W=/scr/hyeonhoo/code/armnet-rlt-collect
C27=/scr/hyeonhoo/code/armnet-rlt/tools/collect2027
. /scr/hyeonhoo/code/armnet-rlt/tools/paper-runs-env.sh
if [ "${CELL:-}" = cell-03 ]; then
  export PUBLIC_HOST=snoopy1-rlt2.tail6b5a61.ts.net FRONT_PORT=20061 LEARNER_PORT=20063 POLICY_PORT=20062 RLT_POLICY_INSTANCE=20062b
  export TLS_CERT=/scr/hyeonhoo/tailscale/certs/$PUBLIC_HOST.crt TLS_KEY=/scr/hyeonhoo/tailscale/certs/$PUBLIC_HOST.key
fi
# Same camera aim and rail range on both cells unless align.env (written by align.py) says otherwise.
export RLT_CELL_CAMERA_AIM="" RLT_CELL_RAIL=""
[ -f "$C27/state/align.env" ] && . "$C27/state/align.env"
export RECORD=1 RECORD_PUBLIC=1
export UV_BUILD_CONSTRAINT=/scr/hyeonhoo/code/armnet-rlt/tools/collect2027/state/build-constraints.txt
