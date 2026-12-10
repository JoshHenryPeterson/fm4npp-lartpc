#!/bin/bash
# Submit the light-tokenizer ablation pipeline (docs/light_tok_ablation_plan.md). Nothing runs on the login node afterwards;
# the jobs run the code of the ablt WORKTREE (QLFM_ROOT defaults to it and is sent with every qsub).
#   ablt_submit.sh                 submit stage 0 (smoke / gate); on GATE_OK it submits stage T (SBND truth) and the stage-1 pretrain jobs
#                                  of L1, L2, L0' (each resubmits itself until `done`, then submits its fine-tune job); the fine-tune that
#                                  completes L1 + L2 + stage T submits the first-pass summary (stage 3), which writes decision_seed2.json and,
#                                  with SEED2=auto, submits L1'/L2'; the last required fine-tune submits the final summary (stage 4).
#   ablt_submit.sh --resume        from files on disk: submit what is missing (stage 0 if no GATE_OK, else stage T, per arm the first
#                                  incomplete stage, summaries); chain-forward continues from there
#   ablt_submit.sh --chain         fallback if qsub from compute nodes is not allowed: submit stages at once linked by -W depend=afterok
#                                  (stages exit nonzero when incomplete; recover with --resume --chain)
#   ablt_submit.sh --seed2 L1|L2|both   (SEED2=manual, or to override the decision) record the second-seed arm(s) in seed2_arms and submit
#                                  their pretrain/fine-tune stages; needs decision_seed2.json (stage 3 done)
# Env: SEED2=auto|manual (default auto), QUEUES_S{0..4,T}, WALL_S{n}, MAX_RETRY_S{n}, QLFM_PBS_ACCOUNT, ABL, DRYRUN=1 (print the qsub
# commands instead of running them; writes nothing; point ABL at a scratch dir for a clean dry run).
RESUME=0; CHAIN=0; SEED2ARG=""
while [ $# -gt 0 ]; do case $1 in --resume) RESUME=1;; --chain) CHAIN=1;; --seed2) shift; SEED2ARG=$1;; -h|--help) sed -n 2,16p "$0"; exit 0;; *) echo "unknown arg $1"; exit 2;; esac; shift; done
[ $CHAIN = 1 ] && export CHAIN_MODE=1
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/ablt_common.sh"
[ $DRYRUN = 1 ] || mkdir -p $ABL/logs $ABL/tasks
check_code 0 || { echo "code check failed (see $ABL/STATUS)"; exit 1; }
if [ -n "$SEED2ARG" ]; then   # second seed: L0' jobs may still be queued; refuse only for a '-arm or summary job
  if qstat -u $USER -w 2>/dev/null | grep -Eq ' (ablt_s1_L1p1|ablt_s1_L2p1|ablt_s2_L1p1|ablt_s2_L2p1|ablt_s3|ablt_s4)'; then
    echo "an L1'/L2'/summary ablt job is already queued/running:"; qstat -u $USER -w | grep -E ' (ablt_s1_L1p1|ablt_s1_L2p1|ablt_s2_L1p1|ablt_s2_L2p1|ablt_s3|ablt_s4)'; [ $DRYRUN = 1 ] || exit 1
  fi
elif qstat -u $USER -w 2>/dev/null | grep -Eq ' ablt_s'; then
  echo "an ablt job is already queued/running:"; qstat -u $USER -w | grep -E ' ablt_s'; [ $DRYRUN = 1 ] || exit 1
fi
echo "queue state of your other jobs (debug/debug-scaling allow ONE queued job per user):"; qstat -u $USER 2>/dev/null | tail -n +4
if [ $DRYRUN != 1 ] && [ -z "$SEED2ARG" ]; then rm -f $ABL/GATE_FAIL; rmdir $ABL/tasks/s3.lock $ABL/tasks/s4.lock 2>/dev/null; fi

sub_arm() {   # sub_arm ARM: submit the first incomplete stage of an arm; in chain mode stages 1 and 2 are linked; appends stage-2 job ids to FTS
  local arm=$1 j j2
  if ! stage_complete 1 $arm; then
    j=$(submit_stage 1 $arm 0 $2) || exit 1; echo "$arm: stage1 $j"
    if [ $CHAIN = 1 ]; then j2=$(submit_stage 2 $arm 0 $j) || exit 1; FTS+=($j2); echo "$arm: stage2 $j2"; fi
  elif ! stage_complete 2 $arm; then j=$(submit_stage 2 $arm 0 $2) || exit 1; echo "$arm: stage2 $j"; FTS+=($j)
  fi
}
FTS=()

if [ -n "$SEED2ARG" ]; then
  [ -f $ABL/GATE_OK ] || { echo "no GATE_OK"; exit 1; }
  [ -f $ABL/decision_seed2.json ] || { echo "no decision_seed2.json yet (stage 3 not done): $ABL/summary_pass1.md"; exit 1; }
  case $SEED2ARG in L1) A2="abl_lt_flash_ps1";; L2) A2="abl_lt_pmtflash_ps1";; both) A2="abl_lt_flash_ps1 abl_lt_pmtflash_ps1";; *) echo "--seed2 L1|L2|both"; exit 2;; esac
  for arm in $A2; do
    if [ -f $ABL/pre/$arm/done ]; then echo "$arm already has a finished pretrain ($ABL/pre/$arm/done); use --resume to continue it"; [ $DRYRUN = 1 ] || exit 1; fi
  done
  [ $DRYRUN = 1 ] || printf '%s\n' $A2 > $ABL/seed2_arms
  [ $DRYRUN = 1 ] || status 3 "seed2 arms set by ablt_submit.sh --seed2 $SEED2ARG: $A2"
  for arm in $A2; do
    sub_arm $arm
  done
  if [ $CHAIN = 1 ] && [ ${#FTS[@]} -gt 0 ]; then j4=$(submit_stage 4 "" 0 $(IFS=:; echo "${FTS[*]}")) || exit 1; echo "stage 4: $j4"
  elif [ ${#FTS[@]} -eq 0 ]; then
    if [ $DRYRUN != 1 ] && final_ready && [ ! -f $ABL/COMPLETE ] && mkdir $ABL/tasks/s4.lock 2>/dev/null; then j4=$(submit_stage 4 "" 0) || exit 1; echo "stage 4: $j4"; fi
  fi
elif [ ! -f $ABL/GATE_OK ]; then
  s0=$(submit_stage 0 "" 0) || exit 1
  echo "stage 0: $s0"
  if [ $CHAIN = 1 ]; then
    jt=$(submit_stage T "" 0 $s0) || exit 1; echo "stage T: $jt"
    for arm in $ARMS_FIRST; do sub_arm $arm $s0; done     # the stage-1 job depends on the gate; stage 2 on its stage 1
    # stage 3 after the L1 and L2 fine-tunes (first two entries of FTS are L1, L2) and stage T
    j3=$(submit_stage 3 "" 0 $jt:${FTS[0]}:${FTS[1]}) || exit 1; echo "stage 3: $j3 (then: ablt_submit.sh --seed2 L1|L2|both --chain)"
  fi
else
  [ $RESUME = 1 ] || [ $DRYRUN = 1 ] || { echo "GATE_OK already exists; use --resume to continue"; exit 1; }
  [ -f $ABL/COMPLETE ] && { echo "all complete ($ABL/COMPLETE)"; exit 0; }
  if ! statsT_done; then jt=$(submit_stage T "" 0) || exit 1; echo "stage T: $jt"; fi
  ARMS_R="$ARMS_FIRST $(seed2_arms | tr '\n' ' ')"
  if [ -f $ABL/decision_seed2.json ] && [ ! -f $ABL/seed2_arms ] && [ "$SEED2" = auto ] && [ $DRYRUN != 1 ]; then
    $PY -c "import json; print('\n'.join(json.load(open('$ABL/decision_seed2.json'))['arms']))" > $ABL/seed2_arms
    ARMS_R="$ARMS_FIRST $(seed2_arms | tr '\n' ' ')"
  fi
  for arm in $ARMS_R; do sub_arm $arm; done
  if [ $DRYRUN != 1 ]; then      # summaries whose inputs are all there (take the same mkdir locks as chain_forward)
    if first_pass_done && [ ! -f $ABL/summary_pass1.json ] && mkdir $ABL/tasks/s3.lock 2>/dev/null; then j3=$(submit_stage 3 "" 0) || exit 1; echo "stage 3: $j3"; fi
    if final_ready && mkdir $ABL/tasks/s4.lock 2>/dev/null; then j4=$(submit_stage 4 "" 0) || exit 1; echo "stage 4: $j4"; fi
  fi
fi
echo "status: bash $QLFM_ROOT/scripts/ablt_status.sh   (STATUS: $ABL/STATUS, logs: $ABL/logs/)"
