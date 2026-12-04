#!/bin/bash
# Light-tokenizer ablation status (from files): STATUS tail, queued ablt jobs, per-arm pretrain step and fine-tune counts.
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/ablt_common.sh"
echo "== $ABL/STATUS (tail) =="; tail -n ${1:-20} $ABL/STATUS 2>/dev/null || echo "(none)"
echo; echo "== qstat (ablt jobs) =="; qstat -u $USER -w 2>/dev/null | grep -E ' ablt_s' || echo "(none queued/running)"
echo; echo "== completion =="
echo "gate:     $([ -f $ABL/GATE_OK ] && { echo OK; sed "s/^/          /" $ABL/smoke/throughput.txt 2>/dev/null; true; } || { [ -f $ABL/GATE_FAIL ] && { echo FAIL; sed 's/^/          /' $ABL/GATE_FAIL; } || echo "not passed"; })"
echo "stage T:  $(statsT_done && echo "done: $(tr -d '\n ' < $ABL/paper/t2_cut.json | grep -o '"cut_pe":[0-9.]*')" || echo pending)"
echo "L0 (reused, $L0_PRE): fine-tunes $(l0_ft_done)/3"
for a in $ARMS_ALL; do
  [ $(arm_ft_done $a) -gt 0 ] || [ -d $ABL/pre/$a ] || case " $ARMS_FIRST $(seed2_arms | tr '\n' ' ') " in *" $a "*) ;; *) continue;; esac
  l=$ABL/pre/$a/log.jsonl; st=$([ -f $l ] && tail -n 3 $l | grep -o '"step": [0-9]*' | tail -1 | grep -o '[0-9]*')
  echo "$(arm_short $a) $a: pretrain step ${st:-0}/34000 $([ -f $ABL/pre/$a/done ] && echo done)   fine-tunes $(arm_ft_done $a)/3"
done
echo "second-seed decision: $([ -f $ABL/decision_seed2.json ] && $PY -c "import json;d=json.load(open('$ABL/decision_seed2.json'));print(d['choice'],d['arms'],'(SEED2 mode:',d.get('seed2_mode'),')')" || echo "not yet")   seed2_arms: $(seed2_arms | tr '\n' ' ')"
echo "summary pass 1: $([ -f $ABL/summary_pass1.md ] && echo yes || echo no)   summary: $([ -f $ABL/summary.md ] && echo yes || echo no)   COMPLETE: $([ -f $ABL/COMPLETE ] && echo yes || echo no)"
echo "failed tasks (.fails):"; ls $ABL/down/*.fails 2>/dev/null | sed 's/^/    /' || true
[ -f $ABL/COMPLETE ] || echo "if nothing is queued and not complete: bash $QLFM_ROOT/scripts/ablt_submit.sh --resume"
