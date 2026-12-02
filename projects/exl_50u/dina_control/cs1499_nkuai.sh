#!/bin/bash
# nkuai（dina-train3）32 核，只跑种子 3，精确 1,200,000 步。
# 不要提交到电光云队列。不要在本开发机执行。结果目录必须是新的。
set -euo pipefail
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

: "${FC_ROOT:?set FC_ROOT to this checkout}"
: "${DINA_ROOT:?set DINA_ROOT to the old-device DINA mirror}"
: "${DINA_PYTHON:?}"
: "${RUN_ROOT:?set RUN_ROOT to a new results root, not a voided run}"
SEED=3
export DINA_NUM_PLANTS=32
cd "$FC_ROOT"
export PYTHONPATH="${FC_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export DINA_ROOT
export DINA_BUDGET_STEPS=1200000
export DINA_TRAIN_BATCH=960
export DINA_E1_FROM_ITERATION=980
export DINA_RESULTS_DIR="${RUN_ROOT}/cs1499/seed_${SEED}"
unset DINA_E1_RECORD_ONLY
unset DINA_INITIAL_CHECKPOINT
unset DINA_LR
unset DINA_NUM_ITERS

PLANT="$DINA_ROOT/python/exl-50U/plant_server.py"
if [[ ! -f "$PLANT" ]]; then
  echo "没有植物程序 $PLANT，退出" >&2
  exit 1
fi

"$DINA_PYTHON" - << 'PY'
import os
from projects.exl_50u.dina_control.default_ray import drop_step, iters_for_budget
from projects.exl_50u.dina_control.selection import (
    E1_FACTOR, E1_PATIENCE, EARLY_STOP_STEPS, e1_count_from_iteration,
)
assert os.environ["DINA_BUDGET_STEPS"] == "1200000"
assert os.environ["DINA_TRAIN_BATCH"] == "960"
assert os.environ["DINA_E1_FROM_ITERATION"] == "980"
assert "DINA_E1_RECORD_ONLY" not in os.environ
assert "DINA_INITIAL_CHECKPOINT" not in os.environ
assert drop_step(1_200_000) == 921_600
assert iters_for_budget(1_200_000) == 1250
assert e1_count_from_iteration() == 980
assert E1_FACTOR == 0.98 and E1_PATIENCE == 6
assert EARLY_STOP_STEPS == 200_000
print("preflight-ok", flush=True)
PY

"$DINA_PYTHON" -m projects.exl_50u.dina_control.cs1499_node preflight

mkdir -p "$DINA_RESULTS_DIR"
exec "$DINA_PYTHON" -m projects.exl_50u.dina_control.train \
  --profile full \
  --seed 3 \
  --run-tag cs1499 \
  --train-batch 960 \
  --num-iters 1250 \
  --num-plants 32 \
  --require-clean \
  --train-shots 14488,14793,14794 \
  --val-shot 14795 \
  --start-ms 660,680,700,720,740
