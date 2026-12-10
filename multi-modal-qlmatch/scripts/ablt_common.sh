# Source me: shared helpers for the light-tokenizer ablation pipeline (docs/light_tok_ablation_plan.md).
# Modelled on abl1_common.sh: all state is on the filesystem; every stage is idempotent and chain-forwards (submits its
# successor from inside its PBS job). CHAIN_MODE=1: no resubmission, stages exit nonzero when incomplete (used with
# ablt_submit.sh --chain, linked by -W depend=afterok).
#   stage 0  smoke / gate (1 node)                 -> W/ablt/GATE_OK | GATE_FAIL
#   stage T  SBND light stats + truth.npz (1 node, CPU) -> W/ablt/paper/{light_stats,truth}.npz, t2_cut.json
#   stage 1  pretrain, one job per arm (1 node, self-resubmitting resume chain)
#   stage 2  fine-tune, one job per arm (1 node, 3 seeds on 3 GPUs via run_queue.sh)
#   stage 3  first-pass summary (L0, L1, L2) + second-seed decision (decision_seed2.json; SEED2=auto submits it)
#   stage 4  final summary (summary.md, COMPLETE)
# This pipeline must run the CODE OF THE ablt WORKTREE: QLFM_ROOT defaults to it and is propagated on every qsub.
ABLT_WT=/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-wt-ablt/multi-modal-qlmatch
export QLFM_ROOT=${QLFM_ROOT:-$ABLT_WT}
source "$QLFM_ROOT/scripts/env.sh"
export ABL=${ABL:-$QLFM_WORK/ablt}
export W=$QLFM_WORK
export Y=$QLFM_REF_WORK
export PY=$QLFM_WORK/tools/pimm/.venv/bin/python        # all arms (spconv); NOT the conda python of env.sh
unset PYTHONHOME
export PYTHONPATH=$QLFM_ROOT
export QLFM_DETECTOR=sbnd
export CHAIN_MODE=${CHAIN_MODE:-0}
export RETRY=${RETRY:-0}
export DRYRUN=${DRYRUN:-0}                 # 1: submit_stage prints the qsub command instead of running it
export SEED2=${SEED2:-auto}                # auto | manual: who chooses the second-seed flash arm(s) after stage 3
SEEDS="0 1 2"
CORPUS=$W/cache/sbnd_m/bnb,$W/cache/sbnd_m/nuecc,$W/cache/sbnd_m/ncdr
SPLITS=$W/cache/splits_sbnd_full.npz
# L0 (seed 0) is reused read-only from the charge-stem round
export L0_PRE=$W/abl1/pre/abl1_nostem
export L0_DOWN=$W/abl1/down
# first-pass arms (pretrained in stage 1); the second-seed flash arms are added by stage 3 (file $ABL/seed2_arms)
ARMS_FIRST="abl_lt_flash abl_lt_pmtflash abl1_nostem_ps1"
ARMS_ALL="abl_lt_flash abl_lt_pmtflash abl1_nostem_ps1 abl_lt_flash_ps1 abl_lt_pmtflash_ps1"

arm_short() { case $1 in abl_lt_flash) echo L1;; abl_lt_pmtflash) echo L2;; abl1_nostem_ps1) echo L0p1;; abl_lt_flash_ps1) echo L1p1;;
                         abl_lt_pmtflash_ps1) echo L2p1;; *) echo "bad arm $1" >&2; return 1;; esac; }
arm_tok()   { case $1 in abl_lt_flash|abl_lt_flash_ps1) echo flash;; abl_lt_pmtflash|abl_lt_pmtflash_ps1) echo pmt_flash;;
                         abl1_nostem_ps1) echo pmt;; *) echo "bad arm $1" >&2; return 1;; esac; }
arm_seed()  { case $1 in *_ps1) echo 1;; *) echo 0;; esac; }
seed2_arms() { [ -f $ABL/seed2_arms ] && cat $ABL/seed2_arms; }                 # arm dir names chosen for the second seed
arms_required() { echo $ARMS_FIRST $(seed2_arms); }                              # arms that stage 4 waits for

# ---- per-stage PBS resources (overridable: QUEUES_S{0..4,T}, WALL_S{n}, MAX_RETRY_S{n}) -----------------------------------
# Everything defaults to `preemptable` (20 queued per user); the later queues are fallbacks tried when qsub is rejected.
stage_queues() { local v=QUEUES_S$1 d; case $1 in 0) d="preemptable debug-scaling debug";; 1|2|T) d="preemptable prod";; *) d="preemptable debug-scaling debug prod";; esac
                 local x=${!v:-$d}; echo ${x//:/ }; }
stage_wall()   { local v=WALL_S$1 d; case $1 in 0|T) d=01:00:00;; 1) d=05:00:00;; 2) d=02:00:00;; *) d=02:00:00;; esac; echo ${!v:-$d}; }
stage_maxretry() { local v=MAX_RETRY_S$1 d; case $1 in 0) d=0;; 1) d=6;; 2) d=4;; T) d=2;; *) d=3;; esac; echo ${!v:-$d}; }

status() {   # status STAGE MESSAGE...  -> "date jobid stageN [ARM] message" in $ABL/STATUS
  local st=$1 jid=login; shift
  [ -n "$PBS_JOBID" ] && jid=${PBS_JOBID%%.*}
  if [ "$DRYRUN" = 1 ]; then echo "[DRYRUN status] stage${st}${ARM:+ $ARM} $*" >&2; return 0; fi
  mkdir -p $ABL; echo "$(/bin/date +%F_%T) $jid stage${st}${ARM:+ $ARM} $*" >> $ABL/STATUS
}

check_code() {   # every stage: run the ablt worktree code on branch ablt; log the commit
  local br head dirty
  case "$QLFM_ROOT" in *-wt-ablt/*) ;; *) status ${1:-0} "FATAL: QLFM_ROOT=$QLFM_ROOT is not the ablt worktree"; return 1;; esac
  br=$(git -C $QLFM_ROOT rev-parse --abbrev-ref HEAD 2>&1); head=$(git -C $QLFM_ROOT rev-parse HEAD 2>&1)
  dirty=$(git -C $QLFM_ROOT status --porcelain --untracked-files=no 2>/dev/null | wc -l)
  [ "$br" = ablt ] || { status ${1:-0} "FATAL: branch of $QLFM_ROOT is '$br', expected ablt"; return 1; }
  status ${1:-0} "code: $QLFM_ROOT branch=$br HEAD=$head modified_tracked_files=$dirty python=$PY"
  [ -x "$PY" ] || { status ${1:-0} "FATAL: $PY not executable"; return 1; }
}

# ---- recipes -------------------------------------------------------------------------------------------------------------
# abl1_nostem recipe (= $WA/scripts/abl1_common.sh PRE_ARGS_COMMON with --charge-stem mlp --stem-visible-only 0) + the arm's
# --light-tok and --seed. --pmt-pos v2 for every arm (ignored by the flash token) so args.json differs only in light_tok / seed.
PRE_ARGS_COMMON="--corpus $CORPUS --splits $SPLITS --subset pre_f0.90 --bs 64 --lr 1.5e-4 --wd 0.05 --warmup 0.05 --d 384 --depth 12 --heads 6 --pos-mode centroid --max-tokens 4096 --mask-ratio 0.6 --log-every 100 --val-every 4000 --n-val 2048 --steps 34000 --light 1 --width native --domain sim --pmt-pos v2 --pos3d 0 --blobs 0 --aux3d-weight 0"
pre_args() { echo "$PRE_ARGS_COMMON --charge-stem mlp --stem-visible-only 0 --light-tok $(arm_tok $1) --seed $(arm_seed $1)"; }
# fine-tune = abl1 ft_line (with --corpus) with this round's fm.pt / out; every arm has the mlp stem.
# run_queue.sh appends --time-limit. ft_line ARM SEED
ft_line() {
  echo "@pimm qlfm.train_multitask --mode finetune --fm $ABL/pre/$1/fm.pt --backbone qlfm --late-light 0 --pmt-pos v2 --charge-stem mlp --label-frac 0.01 --seed $2 --max-steps 6000 --n-test 10000 --corpus $CORPUS --splits $SPLITS --domain sim --out $ABL/down/${1}_finetune_s$2"
}
make_ft_tasks() {   # $ABL/tasks/ft_ARM.txt
  mkdir -p $ABL/tasks $ABL/down $ABL/logs; : > $ABL/tasks/ft_$1.txt
  local s; for s in $SEEDS; do ft_line $1 $s >> $ABL/tasks/ft_$1.txt; done
}

# ---- completion state (from files) ---------------------------------------------------------------------------------------
arm_ft_done() { local n=0 s; for s in $SEEDS; do [ -f $ABL/down/$1_finetune_s$s/metrics.json ] && n=$((n+1)); done; echo $n; }
l0_ft_done() { local n=0 s; for s in $SEEDS; do [ -f $L0_DOWN/abl1_nostem_finetune_s$s/metrics.json ] && n=$((n+1)); done; echo $n; }
statsT_done() { [ -f $ABL/paper/truth.npz ] && [ -f $ABL/paper/t2_cut.json ]; }
first_pass_done() { [ $(arm_ft_done abl_lt_flash) -eq 3 ] && [ $(arm_ft_done abl_lt_pmtflash) -eq 3 ] && [ $(l0_ft_done) -eq 3 ] && statsT_done; }
final_ready() {   # every required arm fine-tuned, stage T done and the second-seed decision exists
  local a; [ -f $ABL/decision_seed2.json ] && [ -f $ABL/seed2_arms ] && statsT_done || return 1
  for a in $(arms_required); do [ $(arm_ft_done $a) -eq 3 ] || return 1; done
}
stage_complete() {   # stage_complete N [ARM]
  case $1 in
    0) [ -f $ABL/GATE_OK ];;
    T) statsT_done;;
    1) [ -f $ABL/pre/$2/done ];;
    2) [ $(arm_ft_done $2) -eq 3 ];;
    3) [ -f $ABL/summary_pass1.json ] && [ -f $ABL/decision_seed2.json ];;
    4) [ -f $ABL/COMPLETE ];;
  esac
}

# ---- submission -------------------------------------------------------------------------------------------------------------
# submit_stage N [ARM] [RETRY] [DEPEND]: prints the job id. Tries every queue of stage_queues; a rejected qsub is written
# to STATUS (reason) and the next queue is tried; the whole list is retried 3 times (60 s apart) before giving up.
# DRYRUN=1: prints the qsub command (stderr) and returns a fake job id; nothing is submitted or written.
submit_stage() {
  local n=$1 arm=$2 retry=${3:-0} dep=$4 nn=1 w name pass q job err short=""
  [ -n "$arm" ] && short=$(arm_short $arm)
  w=$(stage_wall $n); name=ablt_s$n${short:+_$short}
  local rr=y; [ $n = 0 ] && rr=n
  local log=$ABL/logs/${name}_$(/bin/date +%m%d_%H%M%S)_r$retry.log
  local v="QLFM_ROOT=$QLFM_ROOT,QLFM_WORK=$QLFM_WORK,QLFM_REF_WORK=$QLFM_REF_WORK,QLFM_PBS_ACCOUNT=$QLFM_PBS_ACCOUNT,RETRY=$retry,CHAIN_MODE=$CHAIN_MODE,SEED2=$SEED2,ABL=$ABL"
  [ -n "$arm" ] && v="$v,ARM=$arm"
  local k p vn; for k in 0 1 2 3 4 T; do for p in QUEUES_S WALL_S MAX_RETRY_S; do vn=$p$k; [ -n "${!vn}" ] && v="$v,$vn=${!vn// /:}"; done; done
  local pbs=$QLFM_ROOT/scripts/pbs/ablt_$(case $n in 0) echo smoke;; T) echo stats;; 1) echo pre;; 2) echo ft;; 3|4) echo summary;; esac).pbs
  [ $n = 3 ] || [ $n = 4 ] && v="$v,SUMMARY_STAGE=$n"
  [ $DRYRUN = 1 ] || mkdir -p $ABL/logs
  for pass in 1 2 3; do
    for q in $(stage_queues $n); do
      local cmd=(qsub -A $QLFM_PBS_ACCOUNT -N $name -q $q -l select=$nn:system=polaris -l walltime=$w -l filesystems=home:eagle
                 -j oe -r $rr -o $log)
      [ -n "$dep" ] && cmd+=(-W depend=afterok:$dep)
      cmd+=(-v "$v" $pbs)
      if [ $DRYRUN = 1 ]; then echo "[DRYRUN] ${cmd[*]}" >&2; echo "DRY.$name"; return 0; fi
      if job=$("${cmd[@]}" 2>$ABL/logs/qsub_err.$$); then
        ARM=$arm status $n "submitted $job retry=$retry queue=$q${dep:+ after $dep}: ${cmd[*]}"
        rm -f $ABL/logs/qsub_err.$$; echo "$job"; return 0
      fi
      err=$(head -c 300 $ABL/logs/qsub_err.$$ | tr '\n' ' ')
      ARM=$arm status $n "qsub to $q FAILED (pass $pass): $err"
    done
    [ $pass -lt 3 ] && sleep 60
  done
  rm -f $ABL/logs/qsub_err.$$
  ARM=$arm status $n "SUBMIT FAILED on all queues: $(stage_queues $n)"
  return 1
}

# try_submit_s3 / try_submit_s4: whoever completes the last required piece takes the mkdir lock and submits the summary.
try_submit_s3() {
  first_pass_done || return 0
  [ -f $ABL/summary_pass1.json ] && return 0
  mkdir $ABL/tasks/s3.lock 2>/dev/null || return 0
  submit_stage 3 "" 0 > /dev/null || { rmdir $ABL/tasks/s3.lock; status ${1:-2} "FAILED: cannot submit stage 3 (summary pass 1)"; return 4; }
}
try_submit_s4() {
  final_ready || return 0
  [ -f $ABL/COMPLETE ] && return 0
  mkdir $ABL/tasks/s4.lock 2>/dev/null || return 0
  submit_stage 4 "" 0 > /dev/null || { rmdir $ABL/tasks/s4.lock; status ${1:-2} "FAILED: cannot submit stage 4 (final summary)"; return 4; }
}

chain_forward() {   # chain_forward N ARM : end of a work stage (1: pretrain, 2: fine-tune, T: stats). Never returns.
  local n=$1 arm=$2 mr rc=0
  if stage_complete $n $arm; then
    status $n "COMPLETE-STAGE"
    if [ $CHAIN_MODE = 1 ]; then exit 0; fi
    case $n in
      1) submit_stage 2 $arm 0 > /dev/null || { status $n "FAILED: cannot submit stage 2"; exit 4; };;
      2|T) try_submit_s3 $n || rc=$?
           try_submit_s4 $n || rc=$?
           [ $rc -eq 0 ] || exit 4;;
    esac
    exit 0
  fi
  if [ $CHAIN_MODE = 1 ]; then status $n "INCOMPLETE (chain mode: exiting nonzero; recover with ablt_submit.sh --resume)"; exit 1; fi
  mr=$(stage_maxretry $n)
  if [ $RETRY -lt $mr ]; then
    status $n "incomplete; resubmitting (retry $((RETRY+1))/$mr)"
    submit_stage $n $arm $((RETRY+1)) >/dev/null || { status $n "FAILED: cannot resubmit"; exit 4; }
    exit 0
  fi
  status $n "FAILED: incomplete after $RETRY retries (recover with ablt_submit.sh --resume)"
  exit 2
}

wall_secs() { qstat -f $PBS_JOBID | awk -F'= ' '/Resource_List.walltime/{split($2,a,":"); print a[1]*3600+a[2]*60+a[3]}'; }

fix_done() {   # fix_done ARM: a run killed between its last save() and writing `done` would early-return forever
  local d=$ABL/pre/$1 s
  [ -f $d/done ] && return 0; [ -f $d/ckpt.pt ] || return 0
  s=$($PY - $d/ckpt.pt <<'PYEOF'
import sys, torch
s = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print(s["step"] if s["step"] >= (s.get("steps_final") or s["args"]["steps"]) else "")
PYEOF
)
  [ -n "$s" ] && { echo "$s" > $d/done; status 1 "wrote missing done for $1 (step $s)"; }
}
