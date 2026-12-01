# Source me: helpers for the A1 round-2 addendum (model C, charge-only). Worktree-local.
export QLFM_ROOT=${QLFM_ROOT:-/lus/eagle/projects/LArTPC_FM/jpeterso/fm4npp-lartpc-wt-a1r2add/multi-modal-qlmatch}
source $QLFM_ROOT/scripts/a1r2_common.sh      # env.sh (PY, PYTHONPATH from QLFM_ROOT), watch_tasks, run_tasks
export A1R2=$QLFM_WORK/a1r2add                # status() and watch_tasks write here
export VPY=$QLFM_WORK/tools/venv-mamba/bin/python
status() { mkdir -p $A1R2; echo "$(/bin/date +%F_%T) $*" >> $A1R2/STATUS; }
make_tasks() {
  mkdir -p $A1R2/tasks $A1R2/logs
  : > $A1R2/tasks/train.txt; : > $A1R2/tasks/full.txt
  for s in 0 1 2; do
    echo "qlfm.train_multitask --mode finetune --fm $QLFM_REF_WORK/pre/m_c_f0.90/fm.pt --tasks hit,evt_nu,flavor,energy --label-frac 0.01 --max-steps 6000 --seed $s --n-test 10000 --n-test-light 10000 --n-val 2000 --eval-every 500 --out $A1R2/s3/mt/qlfm_M_C/finetune/f0.01_s$s" >> $A1R2/tasks/train.txt
    echo "qlfm.eval_perturb --run $A1R2/s3/mt/qlfm_M_C/finetune/f0.01_s$s --tasks hit,evt_nu --variants w_meas3d --save-preds nominal,w_meas3d --n-boot 1000 --out $A1R2/full/s3_mt_qlfm_M_C_finetune_f0.01_s$s" >> $A1R2/tasks/full.txt
  done
  echo "qlfm.eval_perturb --run $A1R2/s3/mt/qlfm_M_C/finetune/f0.01_s0 --tasks hit,evt_nu --variants w_meas3d --save-preds nominal,w_meas3d --n-boot 200 --out $A1R2/smoke/s3_mt_qlfm_M_C_finetune_f0.01_s0" > $A1R2/tasks/smoke.txt
}
