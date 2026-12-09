#!/bin/bash
# Submit the architecture-ablation round-1 pipeline (docs/architecture_ablation_round1_plan.md). Nothing runs on the login
# node afterwards; run the code of the abl1 WORKTREE (QLFM_ROOT defaults to it and is sent with every qsub).
#   abl1_submit.sh                 submit stage 0 (smoke / gate); on GATE_OK it submits the 3 pretrain jobs, each of which
#                                  resubmits itself until `done`, then submits its fine-tune job; the last fine-tune job
#                                  submits the summary job (W/abl1/summary.md, COMPLETE).
#   abl1_submit.sh --resume        from files on disk: submit what is missing (stage 0 if no GATE_OK, else per arm the first
#                                  incomplete stage); chain-forward continues from there
#   abl1_submit.sh --chain         fallback if qsub from compute nodes is not allowed: submit all stages at once linked by
#                                  -W depend=afterok (stages exit nonzero when incomplete; recover with --resume --chain)
# Env: QUEUES_S{0..3} (space/colon list, tried in order), WALL_S{n}, MAX_RETRY_S{n}, QLFM_PBS_ACCOUNT.
RESUME=0; CHAIN=0
for a in "$@"; do case $a in --resume) RESUME=1;; --chain) CHAIN=1;; -h|--help) sed -n 2,11p "$0"; exit 0;; *) echo "unknown arg $a"; exit 2;; esac; done
[ $CHAIN = 1 ] && export CHAIN_MODE=1
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/abl1_common.sh"
mkdir -p $ABL/logs $ABL/tasks
check_code 0 || { echo "code check failed (see $ABL/STATUS)"; exit 1; }
if qstat -u $USER -w 2>/dev/null | grep -Eq ' abl1_s[0-3]'; then
  echo "an abl1 job is already queued/running:"; qstat -u $USER -w | grep -E ' abl1_s[0-3]'; exit 1
fi
echo "queue state of your other jobs (debug/debug-scaling allow ONE queued job per user):"; qstat -u $USER 2>/dev/null | tail -n +4
rm -f $ABL/GATE_FAIL; rmdir $ABL/tasks/s3.lock 2>/dev/null
if [ ! -f $ABL/GATE_OK ]; then
  s0=$(submit_stage 0 "" 0) || exit 1
  echo "stage 0: $s0"
  if [ $CHAIN = 1 ]; then
    prev=(); for arm in $ARMS; do
      j1=$(submit_stage 1 $arm 0 $s0) || exit 1; j2=$(submit_stage 2 $arm 0 $j1) || exit 1
      echo "$arm: stage1 $j1 stage2 $j2"; prev+=($j2)
    done
    j3=$(submit_stage 3 "" 0 $(IFS=:; echo "${prev[*]}")) || exit 1; echo "stage 3: $j3"
  fi
else
  [ $RESUME = 1 ] || { echo "GATE_OK already exists; use --resume to continue"; exit 1; }
  [ -f $ABL/COMPLETE ] && { echo "all complete ($ABL/COMPLETE)"; exit 0; }
  fts=()
  for arm in $ARMS; do
    if ! stage_complete 1 $arm; then j=$(submit_stage 1 $arm 0) || exit 1; echo "$arm: stage1 $j"; [ $CHAIN = 1 ] && { j2=$(submit_stage 2 $arm 0 $j) || exit 1; fts+=($j2); echo "$arm: stage2 $j2"; }
    elif ! stage_complete 2 $arm; then j=$(submit_stage 2 $arm 0) || exit 1; echo "$arm: stage2 $j"; fts+=($j)
    fi
  done
  if [ ${#fts[@]} -gt 0 ] && [ $CHAIN = 1 ]; then j3=$(submit_stage 3 "" 0 $(IFS=:; echo "${fts[*]}")) || exit 1; echo "stage 3: $j3"
  elif [ ${#fts[@]} -eq 0 ] && [ $(n_ft_done) -eq 9 ]; then j3=$(submit_stage 3 "" 0) || exit 1; echo "stage 3: $j3"; fi
fi
echo "status: bash $QLFM_ROOT/scripts/abl1_status.sh   (STATUS: $ABL/STATUS, logs: $ABL/logs/)"
