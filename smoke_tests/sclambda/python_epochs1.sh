#!/bin/bash
# Thin wrapper passed as --python-bin to src/scLAMBDA/scripts/run_sclambda_train_eval_task.py.
# The task runner calls run_sclambda_fixed_split.py with default --epochs 50 (same as 09-07); for the smoke test we
# append "--epochs ${SMOKE_EPOCHS:-1}" (argparse: last value wins) and trace imports. Nothing else is changed.
export PYTHONDONTWRITEBYTECODE=1
case "$1" in
  */run_sclambda_fixed_split.py) exec /home2/saigum/envs/gts/bin/python /scratch/saigum_code/smoke_tests/_common/trace_run.py "$@" --epochs "${SMOKE_EPOCHS:-1}" ;;
  *) exec /home2/saigum/envs/gts/bin/python /scratch/saigum_code/smoke_tests/_common/trace_run.py "$@" ;;
esac
