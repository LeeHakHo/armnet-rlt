# Sourced by runs from /scr/hyeonhoo/code/armnet-rlt-paper (branch feat/paper-runs): the
# test-public-env.sh settings with the actor image built from that branch.
. /scr/hyeonhoo/code/armnet-rlt/tools/test-public-env.sh
# Actor image built from feat/paper-runs on 11-26 (scene on the first transition, actor seed);
# digest sha256:e382af368cad...
export IMAGE_REF=europe-north1-docker.pkg.dev/alpha-robotics-476817/customer-images/autorlbench/armnet-rlt-actor:armnet-6f684223eab2
# Funnel 443 -> 20051 is the front (one address for the learner and the policy server).
export FRONT_PORT=20051 LEARNER_PORT=20053 POLICY_PORT=20052 PUBLIC_PORT=443
unset PUBLIC_POLICY_PORT
