#!/bin/bash
# Submit the A1 round-2 addendum as two chained debug jobs (train -> eval). Run from a login node.
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/a1r2add_common.sh"
make_tasks
R=$QLFM_ROOT
J1=$(qsub -N a1r2add_tr -o $A1R2/logs/job_train.log -v QLFM_ROOT=$R,STAGE=train $R/scripts/pbs/a1r2add.pbs) || exit 1
status "submitted train $J1"
# debug allows 1 queued job per user: the dependent eval job goes to debug-scaling
J2=$(qsub -q debug-scaling -N a1r2add_ev -W depend=afterany:$J1 -o $A1R2/logs/job_eval.log -v QLFM_ROOT=$R,STAGE=eval $R/scripts/pbs/a1r2add.pbs) || { echo "eval submit failed; train job $J1 queued"; exit 1; }
status "submitted eval $J2 (after $J1)"
echo "$J1 $J2"
