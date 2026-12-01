#!/bin/bash
# Architecture-ablation round-1 status (from files): STATUS tail, queued jobs, per-arm pretrain step and fine-tune counts.
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/abl1_common.sh"
echo "== $ABL/STATUS (tail) =="; tail -n ${1:-20} $ABL/STATUS 2>/dev/null || echo "(none)"
echo; echo "== qstat (abl1 jobs) =="; qstat -u $USER -w 2>/dev/null | grep -E ' abl1_s[0-3]' || echo "(none queued/running)"
echo; echo "== completion =="
echo "gate:     $([ -f $ABL/GATE_OK ] && { echo OK; sed 's/^/          /' $ABL/smoke/throughput.txt 2>/dev/null; } || { [ -f $ABL/GATE_FAIL ] && { echo FAIL; sed 's/^/          /' $ABL/GATE_FAIL; } || echo "not passed"; })"
for a in $ARMS; do
  l=$ABL/pre/$a/log.jsonl; st=$([ -f $l ] && tail -n 3 $l | grep -o '"step": [0-9]*' | tail -1 | grep -o '[0-9]*')
  echo "$a: pretrain step ${st:-0}/34000 $([ -f $ABL/pre/$a/done ] && echo done)   fine-tunes $(arm_ft_done $a)/3"
done
echo "fine-tunes: $(n_ft_done)/9   summary: $([ -f $ABL/summary.md ] && echo yes || echo no)   COMPLETE: $([ -f $ABL/COMPLETE ] && echo yes || echo no)"
echo "failed tasks (.fails):"; ls $ABL/down/*.fails 2>/dev/null | sed 's/^/    /' || true
[ -f $ABL/COMPLETE ] || echo "if nothing is queued and not complete: bash $QLFM_ROOT/scripts/abl1_submit.sh --resume"
