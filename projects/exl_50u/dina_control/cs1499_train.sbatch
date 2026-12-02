#!/bin/bash
#SBATCH -J cs1499
#SBATCH -p 6703dg62
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=18:00:00
#SBATCH --output=cs1499-%j.out
# 电光云包月队列。一条作业占一个节点，种子 0/1/2 分别用 -w c2n261/c2n262/c2n263。
# 18 小时是墙钟上限，不是要把它跑满。不要提交到 comp、dg83、dg97。不要在登录节点执行本脚本。
# 本文件只留给部署。不要从开发机 sbatch，不要连远端。
set -euo pipefail
export http_proxy=http://172.168.0.1:3128
export https_proxy=http://172.168.0.1:3128
export no_proxy=localhost,127.0.0.1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

: "${FC_ROOT:?set FC_ROOT to this checkout}"
: "${DINA_ROOT:?set DINA_ROOT to the old-device DINA mirror}"
: "${DINA_PYTHON:?}"
: "${RUN_ROOT:?set RUN_ROOT to a new results root, not a voided run}"
: "${SEED:?seed 0, 1 or 2}"
case "$SEED" in
  0|1|2) ;;
  *) echo "电光云只跑种子 0、1、2" >&2; exit 1 ;;
esac
export DINA_NUM_PLANTS=48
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
  echo "没有植物程序 $PLANT，退出，不空转 48 核" >&2
  exit 1
fi

# 原有 preflight-ok。通过之后才做 CS 1499 的断言。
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
  --seed "$SEED" \
  --run-tag cs1499 \
  --train-batch 960 \
  --num-iters 1250 \
  --num-plants 48 \
  --require-clean \
  --train-shots 14488,14793,14794 \
  --val-shot 14795 \
  --start-ms 660,680,700,720,740
