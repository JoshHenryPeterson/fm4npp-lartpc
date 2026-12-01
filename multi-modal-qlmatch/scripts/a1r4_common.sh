# Source me: shared helpers for the A1 round-4 pipeline (docs/a1_check_round_4_plan.md sec. 7): a1r4_submit.sh, a1r4_status.sh
# and the 3 stage PBS jobs. Same design as a1r3_common.sh: all state is on the filesystem, every stage is idempotent and
# chain-forwards (submits its successor from inside its PBS job). CHAIN_MODE=1: no resubmission, stages exit nonzero when
# incomplete (a1r4_submit.sh --chain links them by -W depend=afterok).
# QLFM_ROOT is derived from THIS file's location (the a1r4 worktree), never from a default that could point at main; every qsub
# passes it with -v and every stage asserts branch a1r4 and logs the commit.
export QLFM_ROOT=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)   # unconditional: an inherited QLFM_ROOT=main is ignored
source "$QLFM_ROOT/scripts/env.sh"
export A1R4=${A1R4:-$QLFM_WORK/a1r4}
export Y=$QLFM_REF_WORK
export REF_RUNS=$Y/s3/mt                      # read-only baselines (yuhw)
export CHAIN_MODE=${CHAIN_MODE:-0}
export RETRY=${RETRY:-0}
export EXTRA_R3=${EXTRA_R3:-0}                # also evaluate the 24 round-3 downstream runs with w_angle, w_meas3dv2
export T5=${T5:-0}                            # T5 target test with the new light factors
export BDT_SEEDS=${BDT_SEEDS:-1}
export WORKERS=${WORKERS:-7}                  # eval_perturb DataLoader workers per GPU job
export QUEUE_ORDER=${QUEUE_ORDER:-preemptable:debug:debug-scaling}   # first = default queue; the others are tried if qsub is rejected
EXPECT_BRANCH=a1r4
WIDTH_VARIANTS_R4=w_meas3d,w_meas3dv2,w_meas3dv2_Y,w_meas3dv2_UV,w_angle,w_angle_L,w_angle_Y,w_angle_UV
LIGHT_VARIANTS_R4=l_slow,l_slow_v2,l_comb80,l_comb80_v2
EVAL_VARIANTS=$WIDTH_VARIANTS_R4,$LIGHT_VARIANTS_R4
SAVE_PREDS=nominal,w_meas3dv2,w_meas3dv2_Y,w_meas3dv2_UV,w_angle,w_angle_Y,w_angle_UV,l_comb80_v2
BDT_SAMPLES=beam_on,ext,bnb_overlay

# ---- per-stage PBS resources (overridable: QUEUE_STAGE{0..2}, NODES_STAGE{n}, WALL_STAGE{n}, MAX_RETRY_S{n}) ------------
stage_queue() { local v=QUEUE_STAGE$1; echo ${!v:-${QUEUE_ORDER%%:*}}; }
stage_nodes() { local v=NODES_STAGE$1; local -a d=(1 2 1); echo ${!v:-${d[$1]}}; }   # NODES_STAGE0=1 explicitly (a1r3 default is 2)
stage_wall_for() {   # stage_wall_for N QUEUE: debug* queues are capped at 1 h
  local v=WALL_STAGE$1; local -a d=(01:00:00 01:30:00 01:30:00); local w=${!v:-${d[$1]}}
  if [[ "$2" == debug* ]]; then case $w in 00:*|01:00:00) ;; *) w=01:00:00;; esac; fi
  echo $w
}
stage_maxretry() { local v=MAX_RETRY_S$1; local -a d=(0 3 2); echo ${!v:-${d[$1]}}; }

status() {   # status STAGE_NUMBER MESSAGE...   -> "date jobid stageN message" line in $A1R4/STATUS
  local st=$1 jid=login; shift
  [ -n "$PBS_JOBID" ] && jid=${PBS_JOBID%%.*}
  mkdir -p $A1R4; echo "$(/bin/date +%F_%T) $jid stage${st} $*" >> $A1R4/STATUS
}
assert_root() {   # the jobs must run the a1r4 worktree, not main (existing PBS scripts default to the main checkout)
  local br head
  br=$(git -C $QLFM_ROOT rev-parse --abbrev-ref HEAD 2>/dev/null); head=$(git -C $QLFM_ROOT rev-parse HEAD 2>/dev/null)
  status ${1:-0} "QLFM_ROOT=$QLFM_ROOT branch=$br HEAD=$head dirty=$(git -C $QLFM_ROOT status --porcelain --untracked-files=no 2>/dev/null | wc -l)"
  if [ "$br" != "$EXPECT_BRANCH" ] || [[ "$QLFM_ROOT" != *fm4npp-lartpc-wt-a1r4* ]]; then
    status ${1:-0} "FATAL: QLFM_ROOT is not the a1r4 worktree (branch '$br'); refusing to run"; return 1
  fi
}

# ---- run matrix ---------------------------------------------------------------------------------------------------
eval_runs() {   # lines "NAME RUNDIR"
  local m s
  for m in qlfm_M_CL qlfm_M_C_xf; do for s in 0 1 2; do echo "s3_mt_${m}_finetune_f0.01_s$s $REF_RUNS/$m/finetune/f0.01_s$s"; done; done
}
r3_runs() {     # EXTRA_R3: lines "NAME RUNDIR" for the finished round-3 downstream runs
  local d; for d in $QLFM_WORK/a1r3/down/*/; do [ -f $d/metrics.json ] && echo "r3_$(basename $d) ${d%/}"; done
}
n_eval_expected() { echo $(( $(eval_runs | wc -l) + $( [ "$EXTRA_R3" = 1 ] && r3_runs | wc -l || echo 0 ) )); }
eval_line() {   # eval_line RUNDIR OUT [extra args]; --out is the only --out (run_queue parses it)
  local run=$1 out=$2; shift 2
  local tasks=hit,evt_nu t5=""
  if [ "$T5" = 1 ]; then tasks=hit,evt_nu,light; t5="--t5-targets t_slow,t_slow_v2,t_comb80,t_comb80_v2"; fi
  echo "qlfm.eval_perturb --run $run --tasks $tasks --variants $EVAL_VARIANTS --save-preds $SAVE_PREDS $t5 --n-boot 1000 --workers $WORKERS $* --out $out"
}
make_eval_tasks() {
  mkdir -p $A1R4/tasks $A1R4/logs $A1R4/eval $A1R4/eval_r3
  : > $A1R4/tasks/eval.txt
  local name run
  while read -r name run; do eval_line $run $A1R4/eval/$name >> $A1R4/tasks/eval.txt; done < <(eval_runs)
  if [ "$EXTRA_R3" = 1 ]; then
    while read -r name run; do
      echo "qlfm.eval_perturb --run $run --tasks hit,evt_nu --variants w_angle,w_meas3dv2 --n-boot 1000 --workers $WORKERS --absolute-domain --out $A1R4/eval_r3/$name" >> $A1R4/tasks/eval.txt
    done < <(r3_runs)
  fi
}

# ---- completion state (from files) -------------------------------------------------------------------------------
count_files() { local n=0 f; for f in "$@"; do [ -f "$f" ] && n=$((n+1)); done; echo $n; }
n_eval_done() {
  local n a l=(); while read -r n a; do l+=($A1R4/eval/$n/metrics.json); done < <(eval_runs)
  [ "$EXTRA_R3" = 1 ] && while read -r n a; do l+=($A1R4/eval_r3/$n/metrics.json); done < <(r3_runs)
  count_files "${l[@]}"
}
dump_done() { local s l=(); for s in ${BDT_SAMPLES//,/ }; do l+=($A1R4/bdt/hits_$s.npz); done; l+=($A1R4/bdt/splits.npz); [ $(count_files "${l[@]}") -eq ${#l[@]} ]; }
stage_complete() {   # stage_complete N -> 0 if finished
  case $1 in
    0) [ -f $A1R4/GATE_OK ] ;;
    1) [ $(n_eval_done) -eq $(n_eval_expected) ] && dump_done ;;
    2) [ -f $A1R4/COMPLETE ] ;;
  esac
}
first_incomplete_stage() { local k; for k in 0 1 2; do stage_complete $k || { echo $k; return; }; done; echo 3; }

# ---- submission (login node or chain-forward from inside a job) ---------------------------------------------------
# submit_stage N [RETRY] [DEPEND_JOBID]: prints the job id; each attempt (queue) and failure reason is logged to STATUS. If qsub is
# rejected (e.g. per-user queue limits) the next queue in QUEUE_ORDER is tried, 3 rounds with a pause, before giving up.
submit_stage() {
  local n=$1 retry=${2:-0} dep=$3 nn q w rr=y round
  nn=$(stage_nodes $n)
  mkdir -p $A1R4/logs
  local log=$A1R4/logs/a1r4_s${n}_$(/bin/date +%m%d_%H%M%S)_r$retry.log
  local v="QLFM_ROOT=$QLFM_ROOT,QLFM_WORK=$QLFM_WORK,QLFM_REF_WORK=$QLFM_REF_WORK,QLFM_PBS_ACCOUNT=$QLFM_PBS_ACCOUNT,RETRY=$retry,CHAIN_MODE=$CHAIN_MODE"
  v="$v,EXTRA_R3=$EXTRA_R3,T5=$T5,BDT_SEEDS=$BDT_SEEDS,WORKERS=$WORKERS,QUEUE_ORDER=$QUEUE_ORDER,A1R4=$A1R4"
  local k p vn; for k in 0 1 2; do
    for p in QUEUE_STAGE NODES_STAGE WALL_STAGE MAX_RETRY_S; do vn=$p$k; [ -n "${!vn}" ] && v="$v,$vn=${!vn}"; done
  done
  local -a queues=($(stage_queue $n)); local qq
  for qq in ${QUEUE_ORDER//:/ }; do [ "$qq" != "${queues[0]}" ] && queues+=($qq); done
  for round in 1 2 3; do
    for q in "${queues[@]}"; do
      w=$(stage_wall_for $n $q)
      local cmd=(qsub -A $QLFM_PBS_ACCOUNT -N a1r4_s$n -q $q -l select=$nn:system=polaris -l walltime=$w
                 -l filesystems=home:eagle -j oe -r $rr -o $log)
      [ -n "$dep" ] && cmd+=(-W depend=afterok:$dep)
      cmd+=(-v "$v" $QLFM_ROOT/scripts/pbs/a1r4_stage$n.pbs)
      local job err; err=$(mktemp)
      if job=$("${cmd[@]}" 2>$err) && [ -n "$job" ]; then
        status $n "submitted $job retry=$retry queue=$q${dep:+ after $dep}: ${cmd[*]}"
        rm -f $err; echo "$job"; return 0
      fi
      status $n "qsub rejected on queue $q (round $round): $(head -c 300 $err | tr '\n' ' ')"; rm -f $err
    done
    [ -n "$PBS_JOBID" ] || break          # login node: report at once; inside a job: pause and retry
    sleep 60
  done
  status $n "SUBMIT FAILED on all queues (${queues[*]}): recover with a1r4_submit.sh --resume"
  return 1
}

# chain_forward N: called at the end of stage N (N=1,2 work stages). Never returns.
chain_forward() {
  local n=$1 mr
  if stage_complete $n; then
    status $n "COMPLETE-STAGE"
    if [ $CHAIN_MODE = 1 ] || [ $n -ge 2 ]; then exit 0; fi
    submit_stage $((n+1)) 0 >/dev/null || { status $n "FAILED: cannot submit stage $((n+1))"; exit 4; }
    exit 0
  fi
  if [ $CHAIN_MODE = 1 ]; then status $n "INCOMPLETE (chain mode: exiting nonzero; recover with a1r4_submit.sh --resume)"; exit 1; fi
  mr=$(stage_maxretry $n)
  if [ $RETRY -lt $mr ]; then
    status $n "incomplete; resubmitting (retry $((RETRY+1))/$mr)"
    submit_stage $n $((RETRY+1)) >/dev/null || { status $n "FAILED: cannot resubmit"; exit 4; }
    exit 0
  fi
  status $n "FAILED: incomplete after $RETRY retries (recover with a1r4_submit.sh --resume)"
  exit 2
}

# ---- run_queue helpers (as a1r3_common.sh) ------------------------------------------------------------------------
wall_secs() { qstat -f $PBS_JOBID | awk -F'= ' '/Resource_List.walltime/{split($2,a,":"); print a[1]*3600+a[2]*60+a[3]}'; }
watch_tasks() {  # watch_tasks STAGE TASKFILE: log "task done"/"task FAILED" once per task (run in background)
  local st=$1 tf=$2; declare -A seen
  while true; do
    while read -r line; do
      [ -z "$line" ] && continue
      local out tag
      out=$(echo "$line" | sed -E 's/.*--out ([^ ]+).*/\1/'); tag=$(basename $out)
      [ -n "${seen[$tag]}" ] && continue
      if [ -f $out/metrics.json ]; then status $st "task done: $tag"; seen[$tag]=1
      elif [ $(cat $out.fails 2>/dev/null | wc -l) -ge ${MAX_FAIL:-2} ]; then status $st "task FAILED: $tag (see $out/run.log)"; seen[$tag]=1
      fi
    done < $tf
    sleep 60
  done
}
run_tasks() {  # run_tasks TASKFILE RESERVE_MIN : all nodes of the job, deadline = JOB_T0 + walltime - RESERVE
  local t0=${JOB_T0:-$(/bin/date +%s)} nn=$(sort -u $PBS_NODEFILE | wc -l)
  local deadline=$(( t0 + $(wall_secs) - $2 * 60 ))
  mpiexec -n $nn --ppn 1 --cpu-bind none env RUN_ID="${PBS_JOBID%%.*}@$t0" QLFM_DETECTOR=${QLFM_DETECTOR:-uboone} QLFM_ROOT=$QLFM_ROOT \
    bash $QLFM_ROOT/scripts/run_queue.sh $1 $deadline
}

# ---- stage 0 helpers ----------------------------------------------------------------------------------------------
SMOKE_VARIANTS=$WIDTH_VARIANTS_R4,$LIGHT_VARIANTS_R4
s0_fail() { echo "$*" > $A1R4/smoke/A_FAIL; status 0 "FAIL: $*"; return 1; }
smoke_eval() {   # smoke_eval GPU MODEL OUTSUB VARIANTS SAVE  (background-able)
  local gpu=$1 m=$2 out=$A1R4/smoke/$3 var=$4 save=$5
  [ -f $out/metrics.json ] && return 0
  rm -rf $out; mkdir -p $out
  CUDA_VISIBLE_DEVICES=$gpu $PY -m qlfm.eval_perturb --run $REF_RUNS/$m/finetune/f0.01_s0 --tasks hit,evt_nu --variants $var \
    ${save:+--save-preds $save} --n-boot 50 --workers $WORKERS --max-events 512 --out $out > $A1R4/logs/s0_$3.log 2>&1
}
s0_main() {   # gates 1-6 on the head node (4 GPUs)
  mkdir -p $A1R4/smoke $A1R4/logs $A1R4/tasks; rm -f $A1R4/smoke/A_FAIL
  cd $QLFM_ROOT
  # the jobs must import qlfm from the a1r4 worktree
  $PY -c "import qlfm, sys; sys.exit(0 if qlfm.__file__.startswith('$QLFM_ROOT/') else 1)" \
    || { s0_fail "qlfm is not imported from QLFM_ROOT=$QLFM_ROOT ($($PY -c 'import qlfm; print(qlfm.__file__)' 2>&1 | tail -1))"; return 1; }
  # gate 1: unit tests (earlier rounds unchanged + round 4)
  if [ ! -f $A1R4/smoke/tests_ok ]; then
    local rc=0 t; : > $A1R4/logs/s0_tests.log
    $PY -m pytest -q tests/test_a1r3.py tests/test_a1r4.py >> $A1R4/logs/s0_tests.log 2>&1 || rc=1
    for t in tests/test_a1r2.py tests/test_a1_light.py; do $PY $t >> $A1R4/logs/s0_tests.log 2>&1 || rc=1; done
    [ $rc -eq 0 ] || { s0_fail "gate1: unit tests failed (see logs/s0_tests.log)"; return 1; }
    touch $A1R4/smoke/tests_ok; status 0 "gate1 tests passed"
  fi
  # gates 2-5: smoke evals on 3 GPUs (CL, C+XF with slopes; CL width-only for the slowdown), 20-event BDT dump on the CPU
  smoke_eval 0 qlfm_M_CL eval_cl $SMOKE_VARIANTS nominal,w_meas3d & local p0=$!
  smoke_eval 1 qlfm_M_C_xf eval_cxf $SMOKE_VARIANTS nominal,w_meas3d & local p1=$!
  smoke_eval 2 qlfm_M_CL eval_cl_noslope w_meas3d,w_meas3dv2 "" & local p2=$!
  if [ ! -f $A1R4/smoke/bdt/splits.npz ]; then
    $PY scripts/a1r4_bdt_dump.py --out $A1R4/smoke/bdt --samples $BDT_SAMPLES --max-events 20 --workers 4 --force > $A1R4/logs/s0_dump.log 2>&1 \
      || s0_fail "gate5: smoke dump failed (see logs/s0_dump.log)"
  fi
  wait $p0 $p1 $p2
  [ -f $A1R4/smoke/eval_cl/metrics.json ] && [ -f $A1R4/smoke/eval_cxf/metrics.json ] && [ -f $A1R4/smoke/eval_cl_noslope/metrics.json ] \
    || { s0_fail "gate2-4: a smoke eval_perturb failed (see logs/s0_eval_*.log)"; return 1; }
  [ -f $A1R4/smoke/A_FAIL ] && return 1
  $PY scripts/a1r4_check_smoke.py $A1R4 > $A1R4/logs/s0_smoke_check.log 2>&1 \
    || { s0_fail "gates 2-5: a1r4_check_smoke.py failed (see logs/s0_smoke_check.log)"; return 1; }
  status 0 "gates 2-5 passed: $(grep -E 'slowdown|WARN' $A1R4/logs/s0_smoke_check.log | tr '\n' ';' | head -c 400)"
  # slowdown > 1.5x: record a larger worker count for stage 1 (soft; Polaris nodes have 32 cores for 4 GPUs)
  if [ -f $A1R4/smoke/slowdown.txt ] && $PY -c "import sys; sys.exit(0 if float(open('$A1R4/smoke/slowdown.txt').read())>1.5 else 1)"; then
    echo 10 > $A1R4/WORKERS; status 0 "eval slowdown $(cat $A1R4/smoke/slowdown.txt)x > 1.5: stage 1 will use --workers 10"
  fi
  # gate 6: qsub from a compute node (held test job, then qdel). Not needed in --chain mode.
  if [ $CHAIN_MODE = 1 ]; then status 0 "gate6 skipped (chain mode)"; return 0; fi
  if [ ! -f $A1R4/smoke/qsub_ok ]; then
    local ts=$A1R4/tasks/qsub_test.sh j="" q
    printf '#!/bin/bash\ntrue\n' > $ts
    for q in ${QUEUE_ORDER//:/ }; do
      j=$(qsub -A $QLFM_PBS_ACCOUNT -N a1r4_qsubtest -q $q -l select=1:system=polaris -l walltime=00:05:00 \
          -l filesystems=home:eagle -h $ts 2>$A1R4/logs/s0_qsub.err) && [ -n "$j" ] && break; j=""
    done
    if [ -z "$j" ]; then
      echo "qsub_compute=no: $(head -c 200 $A1R4/logs/s0_qsub.err)" > $A1R4/smoke/qsub_no; return 0
    fi
    qdel $j >/dev/null 2>&1 || { s0_fail "gate6: qdel of $j failed"; return 1; }
    rm -f $A1R4/smoke/qsub_no; touch $A1R4/smoke/qsub_ok; status 0 "gate6 qsub/qdel from compute node ok ($j)"
  fi
  return 0
}
