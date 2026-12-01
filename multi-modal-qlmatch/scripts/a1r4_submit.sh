#!/bin/bash
# Submit the A1 round-4 pipeline (docs/a1_check_round_4_plan.md sec. 7). Nothing runs on the login node afterwards.
#   a1r4_submit.sh                 submit stage 0 only (gates: tests, smoke evals, BDT dump smoke, qsub test); it chain-forwards stages 1-2
#   a1r4_submit.sh --resume        find the first incomplete stage from files on disk and submit that stage
#   a1r4_submit.sh --chain         fallback if qsub from compute nodes is not allowed: submit stages at once, linked by -W depend=afterok
#   a1r4_submit.sh --resume --chain   same, starting at the first incomplete stage
# Env: EXTRA_R3=1, T5=1, BDT_SEEDS=3, WORKERS, QUEUE_ORDER (default preemptable:debug:debug-scaling), QUEUE_STAGE{0..2}, NODES_STAGE{n},
#      WALL_STAGE{n}, MAX_RETRY_S{n}, QLFM_PBS_ACCOUNT. QLFM_ROOT is the worktree this script lives in and is passed to every job (-v).
RESUME=0; CHAIN=0
for a in "$@"; do case $a in --resume) RESUME=1;; --chain) CHAIN=1;; -h|--help) sed -n 2,9p "$0"; exit 0;; *) echo "unknown arg $a"; exit 2;; esac; done
[ $CHAIN = 1 ] && export CHAIN_MODE=1
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/a1r4_common.sh"
mkdir -p $A1R4/logs $A1R4/tasks
assert_root 0 || { echo "QLFM_ROOT=$QLFM_ROOT is not the a1r4 worktree on branch a1r4"; exit 1; }
if qstat -u $USER -w 2>/dev/null | grep -Eq ' a1r4_s[0-2] '; then
  echo "an a1r4 job is already queued/running:"; qstat -u $USER -w | grep -E ' a1r4_s[0-2] '; exit 1
fi
first=$(first_incomplete_stage)
if [ $RESUME = 1 ]; then
  [ $first -ge 3 ] && { echo "all stages complete ($A1R4/COMPLETE); nothing to do"; exit 0; }
  start=$first
else
  [ $first -ge 1 ] && { echo "stage 0 already passed (GATE_OK exists); use --resume to continue from stage $first"; exit 1; }
  start=0
fi
rm -f $A1R4/GATE_FAIL
echo "starting at stage $start (chain=$CHAIN A1R4=$A1R4 QLFM_ROOT=$QLFM_ROOT EXTRA_R3=$EXTRA_R3 T5=$T5 BDT_SEEDS=$BDT_SEEDS)"
if [ $CHAIN = 1 ]; then
  prev=""
  for k in $(seq $start 2); do
    prev=$(submit_stage $k 0 $prev) || exit 1
    echo "stage $k: $prev"
  done
else
  job=$(submit_stage $start 0) || { echo "qsub failed on all queues; see $A1R4/STATUS"; exit 1; }
  echo "stage $start: $job"
fi
echo "progress: bash $QLFM_ROOT/scripts/a1r4_status.sh   (STATUS: $A1R4/STATUS, logs: $A1R4/logs/)"
