# Source me: shared helpers for the architecture-ablation round-1 pipeline (docs/architecture_ablation_round1_plan.md).
# Modelled on a1r3_common.sh: all state is on the filesystem; every stage is idempotent and chain-forwards (submits its
# successor from inside its PBS job). CHAIN_MODE=1: no resubmission, stages exit nonzero when incomplete (used with
# abl1_submit.sh --chain, linked by -W depend=afterok).
#   stage 0  smoke / gate (1 node)             -> W/abl1/GATE_OK | GATE_FAIL
#   stage 1  pretrain, one job per arm (1 node, self-resubmitting resume chain)
#   stage 2  fine-tune, one job per arm (1 node, 3 seeds on 3 GPUs via run_queue.sh)
#   stage 3  summary (W/abl1/summary.md, COMPLETE)
# This pipeline must run the CODE OF THE abl1 WORKTREE: QLFM_ROOT defaults to it and is propagated on every qsub.
ABL1_WT=/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-wt-abl1/multi-modal-qlmatch
export QLFM_ROOT=${QLFM_ROOT:-$ABL1_WT}
source "$QLFM_ROOT/scripts/env.sh"
export ABL=${ABL:-$QLFM_WORK/abl1}
export W=$QLFM_WORK
export Y=$QLFM_REF_WORK
export PY=$QLFM_WORK/tools/pimm/.venv/bin/python        # all arms (spconv); NOT the conda python of env.sh
unset PYTHONHOME
export PYTHONPATH=$QLFM_ROOT
export QLFM_DETECTOR=sbnd
export CHAIN_MODE=${CHAIN_MODE:-0}
export RETRY=${RETRY:-0}
export PYTORCH_ALLOC_CONF=expandable_segments:True   # fine-tune OOM fragmentation (hybrid arm, 40 GB A100)
ARMS="abl1_nostem abl1_hwstem abl1_hybrid"
SEEDS="0 1 2"
CORPUS=$W/cache/sbnd_m/bnb,$W/cache/sbnd_m/nuecc,$W/cache/sbnd_m/ncdr
SPLITS=$W/cache/splits_sbnd_full.npz

arm_stem() { case $1 in abl1_nostem) echo mlp;; abl1_hwstem) echo cnn;; abl1_hybrid) echo hybrid;; *) echo "bad arm $1" >&2; return 1;; esac; }
arm_vis()  { [ "$(arm_stem $1)" = mlp ] && echo 0 || echo 1; }     # --stem-visible-only

# ---- per-stage PBS resources (overridable: QUEUES_S{0..3}, NODES_S{n}, WALL_S{n}, MAX_RETRY_S{n}) ----------------------
# Polaris: debug and debug-scaling allow ONE queued job per user (and the a1r2add campaign uses them), so everything
# defaults to `preemptable` (20 queued per user, 72 h); the later queues are fallbacks tried when qsub is rejected.
stage_queues() { local v=QUEUES_S$1; local -a d=("preemptable debug-scaling debug" "preemptable prod" "preemptable prod" "preemptable debug-scaling debug prod"); local x=${!v:-${d[$1]}}; echo ${x//:/ }; }
stage_wall()   { local v=WALL_S$1; local -a d=(01:00:00 05:00:00 02:00:00 00:20:00); echo ${!v:-${d[$1]}}; }
stage_maxretry() { local v=MAX_RETRY_S$1; local -a d=(0 6 4 3); echo ${!v:-${d[$1]}}; }

status() {   # status STAGE MESSAGE...  -> "date jobid stageN [ARM] message" in $ABL/STATUS
  local st=$1 jid=login; shift
  [ -n "$PBS_JOBID" ] && jid=${PBS_JOBID%%.*}
  mkdir -p $ABL; echo "$(/bin/date +%F_%T) $jid stage${st}${ARM:+ $ARM} $*" >> $ABL/STATUS
}

check_code() {   # every stage: run the abl1 worktree code on branch abl1; log the commit
  local br head dirty
  case "$QLFM_ROOT" in *-wt-abl1/*) ;; *) status ${1:-0} "FATAL: QLFM_ROOT=$QLFM_ROOT is not the abl1 worktree"; return 1;; esac
  br=$(git -C $QLFM_ROOT rev-parse --abbrev-ref HEAD 2>&1); head=$(git -C $QLFM_ROOT rev-parse HEAD 2>&1)
  dirty=$(git -C $QLFM_ROOT status --porcelain --untracked-files=no 2>/dev/null | wc -l)
  [ "$br" = abl1 ] || { status ${1:-0} "FATAL: branch of $QLFM_ROOT is '$br', expected abl1"; return 1; }
  status ${1:-0} "code: $QLFM_ROOT branch=$br HEAD=$head modified_tracked_files=$dirty python=$PY"
  [ -x "$PY" ] || { status ${1:-0} "FATAL: $PY not executable"; return 1; }
}

# ---- recipes -------------------------------------------------------------------------------------------------------------
# M CL recipe (Y/sbnd_full/pre/m_cl/args.json) + --pmt-pos v2 + the arm's stem; no Wire-Cell 3D information.
PRE_ARGS_COMMON="--corpus $CORPUS --splits $SPLITS --subset pre_f0.90 --bs 64 --lr 1.5e-4 --wd 0.05 --warmup 0.05 --d 384 --depth 12 --heads 6 --pos-mode centroid --max-tokens 4096 --mask-ratio 0.6 --log-every 100 --val-every 4000 --n-val 2048 --seed 0 --steps 34000 --light 1 --width native --domain sim --pmt-pos v2 --pos3d 0 --blobs 0 --aux3d-weight 0"
pre_args() { echo "$PRE_ARGS_COMMON --charge-stem $(arm_stem $1) --stem-visible-only $(arm_vis $1)"; }
# fine-tune: the plan's "Outputs and interface" command; --corpus added (the train_multitask default is the MicroBooNE
# cache), run_queue.sh appends --time-limit. ft_line ARM SEED [SPLITS_FILE_OVERRIDE]
# hybrid arm only: --accum 2 (two micro-batches of 16, effective batch 32): its fine-tune OOMed on 40 GB at bs 32.
ft_line() {
  local acc=""; [ "$(arm_stem $1)" = hybrid ] && acc=" --accum 2"
  echo "@pimm qlfm.train_multitask --mode finetune --fm $ABL/pre/$1/fm.pt --backbone qlfm --late-light 0 --pmt-pos v2 --charge-stem $(arm_stem $1) --label-frac 0.01 --seed $2 --max-steps 6000 --n-test 10000 --corpus $CORPUS --splits $SPLITS --domain sim${acc} --out $ABL/down/${1}_finetune_s$2"
}
make_ft_tasks() {   # $ABL/tasks/ft_ARM.txt
  mkdir -p $ABL/tasks $ABL/down $ABL/logs; : > $ABL/tasks/ft_$1.txt
  local s; for s in $SEEDS; do ft_line $1 $s >> $ABL/tasks/ft_$1.txt; done
}

# ---- completion state (from files) ---------------------------------------------------------------------------------------
n_pre_done() { local n=0 a; for a in $ARMS; do [ -f $ABL/pre/$a/done ] && n=$((n+1)); done; echo $n; }
arm_ft_done() { local n=0 s; for s in $SEEDS; do [ -f $ABL/down/$1_finetune_s$s/metrics.json ] && n=$((n+1)); done; echo $n; }
n_ft_done() { local n=0 a; for a in $ARMS; do n=$((n + $(arm_ft_done $a))); done; echo $n; }
stage_complete() {   # stage_complete N [ARM]
  case $1 in
    0) [ -f $ABL/GATE_OK ];;
    1) [ -f $ABL/pre/$2/done ];;
    2) [ $(arm_ft_done $2) -eq 3 ];;
    3) [ -f $ABL/COMPLETE ];;
  esac
}

# ---- submission -------------------------------------------------------------------------------------------------------------
# submit_stage N [ARM] [RETRY] [DEPEND]: prints the job id. Tries every queue of stage_queues; a rejected qsub is written
# to STATUS (reason) and the next queue is tried; the whole list is retried 3 times (60 s apart) before giving up.
submit_stage() {
  local n=$1 arm=$2 retry=${3:-0} dep=$4 nn=1 w name pass q job err
  w=$(stage_wall $n); name=abl1_s$n${arm:+_${arm#abl1_}}
  local rr=y; [ $n -eq 0 ] && rr=n
  mkdir -p $ABL/logs
  local log=$ABL/logs/${name}_$(/bin/date +%m%d_%H%M%S)_r$retry.log
  local v="QLFM_ROOT=$QLFM_ROOT,QLFM_WORK=$QLFM_WORK,QLFM_REF_WORK=$QLFM_REF_WORK,QLFM_PBS_ACCOUNT=$QLFM_PBS_ACCOUNT,RETRY=$retry,CHAIN_MODE=$CHAIN_MODE"
  [ -n "$arm" ] && v="$v,ARM=$arm"
  local k p vn; for k in 0 1 2 3; do for p in QUEUES_S WALL_S MAX_RETRY_S; do vn=$p$k; [ -n "${!vn}" ] && v="$v,$vn=${!vn// /:}"; done; done
  local pbs=$QLFM_ROOT/scripts/pbs/abl1_$(case $n in 0) echo smoke;; 1) echo pre;; 2) echo ft;; 3) echo summary;; esac).pbs
  for pass in 1 2 3; do
    for q in $(stage_queues $n); do
      local cmd=(qsub -A $QLFM_PBS_ACCOUNT -N $name -q $q -l select=$nn:system=polaris -l walltime=$w -l filesystems=home:eagle
                 -j oe -r $rr -o $log)
      [ -n "$dep" ] && cmd+=(-W depend=afterok:$dep)
      cmd+=(-v "$v" $pbs)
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

chain_forward() {   # chain_forward N ARM : end of a work stage (1: pretrain, 2: fine-tune). Never returns.
  local n=$1 arm=$2 mr
  if stage_complete $n $arm; then
    status $n "COMPLETE-STAGE"
    if [ $CHAIN_MODE = 1 ]; then exit 0; fi
    if [ $n -eq 1 ]; then
      submit_stage 2 $arm 0 > /dev/null || { status $n "FAILED: cannot submit stage 2"; exit 4; }
    elif [ $(n_ft_done) -eq 9 ] && mkdir $ABL/tasks/s3.lock 2>/dev/null; then
      submit_stage 3 "" 0 > /dev/null || { rmdir $ABL/tasks/s3.lock; status $n "FAILED: cannot submit summary stage"; exit 4; }
    fi
    exit 0
  fi
  if [ $CHAIN_MODE = 1 ]; then status $n "INCOMPLETE (chain mode: exiting nonzero; recover with abl1_submit.sh --resume)"; exit 1; fi
  mr=$(stage_maxretry $n)
  if [ $RETRY -lt $mr ]; then
    status $n "incomplete; resubmitting (retry $((RETRY+1))/$mr)"
    submit_stage $n $arm $((RETRY+1)) >/dev/null || { status $n "FAILED: cannot resubmit"; exit 4; }
    exit 0
  fi
  status $n "FAILED: incomplete after $RETRY retries (recover with abl1_submit.sh --resume)"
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
