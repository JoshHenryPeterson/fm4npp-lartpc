#!/bin/bash
W=/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-work/a1r2add
echo "--- STATUS"; tail -25 $W/STATUS; echo "--- jobs"; qstat -u $USER 2>/dev/null | grep a1r2add
echo "--- fine-tunes"; for s in 0 1 2; do d=$W/s3/mt/qlfm_M_C/finetune/f0.01_s$s; echo "s$s: $(ls $d/metrics.json 2>/dev/null || (tail -c 200 $d/run.log 2>/dev/null | tr '\r\n' '  '))"; done
echo "--- evals"; ls $W/full/*/metrics.json 2>/dev/null
echo "resume/rerun: bash scripts/a1r2add_submit.sh (idempotent)"
