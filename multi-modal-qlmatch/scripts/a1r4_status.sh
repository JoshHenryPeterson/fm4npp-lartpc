#!/bin/bash
# A1 round-4 status: STATUS tail, queued a1r4 jobs, per-stage completion counts (all from files).
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/a1r4_common.sh"
echo "== $A1R4/STATUS (tail) =="; tail -n ${1:-15} $A1R4/STATUS 2>/dev/null || echo "(none)"
echo; echo "== qstat (a1r4 jobs) =="; qstat -u $USER -w 2>/dev/null | grep -E 'a1r4_s[0-2] ' || echo "(none queued/running)"
echo; echo "== completion =="
echo "stage0 gate:      $([ -f $A1R4/GATE_OK ] && echo OK || { [ -f $A1R4/GATE_FAIL ] && { echo FAIL; sed 's/^/                  /' $A1R4/GATE_FAIL; } || echo "not passed"; })"
if grep -q "qsub_compute=no" $A1R4/GATE_OK 2>/dev/null; then
  echo; echo "!!! ACTION NEEDED: stage 0 OK but compute-node qsub is unavailable (no chain-forward)."
  echo "!!! From a login node run:  bash $QLFM_ROOT/scripts/a1r4_submit.sh --resume --chain"; echo
fi
echo "stage1 evals:     $(n_eval_done)/$(n_eval_expected) metrics.json;  BDT dump: $(dump_done && echo done || echo "not done")"
echo "stage2:           part1 $([ -f $A1R4/part1/summary.md ] && echo yes || echo no), part2 $([ -f $A1R4/part2/summary.md ] && echo yes || echo no), bdt wcnu $([ -f $A1R4/bdt/wcnu/DONE ] && echo yes || echo no), cosmic $([ -f $A1R4/bdt/cosmic/DONE ] && echo yes || echo no), figures $(ls $A1R4/figures/*.pdf 2>/dev/null | wc -l)   COMPLETE: $([ -f $A1R4/COMPLETE ] && echo yes || echo no)"
[ -f $A1R4/part1/gate_full.txt ] && echo "full gate 2/3:    $(tail -1 $A1R4/part1/gate_full.txt)"
echo "next incomplete stage: $(first_incomplete_stage)  (3 = all done)"
echo "failed tasks (.fails):"; ls $A1R4/eval/*.fails $A1R4/eval_r3/*.fails 2>/dev/null | sed 's/^/    /' || true
