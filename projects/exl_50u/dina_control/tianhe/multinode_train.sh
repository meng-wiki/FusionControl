#!/bin/bash
# Multi-node layout template for Tianhe TH-eX (plan section 7). NOT validated on
# Tianhe yet: check the partition name, the Apptainer image path and that
# compute nodes can reach each other's TCP ports before the first real job.
#
# Layout: the first node is the Ray head (learner + some plants), the next
# TRAIN_NODES-1 nodes are Ray workers with plants, the last node is the eval
# node (own plants + eval_watcher, outside the Ray cluster).
#
# Submit with, e.g.:  yhbatch -N 5 -p debug6 tianhe/multinode_train.sh
#SBATCH -J dina-v3
#SBATCH --exclusive

set -euo pipefail

: "${DINA_SIF:?set DINA_SIF to the runtime image (.sif)}"
: "${RUN_ROOT:?set RUN_ROOT to a /fs2 directory shared by all nodes}"
FC_ROOT="${FC_ROOT:-$PWD}"
TRAIN_NODES="${TRAIN_NODES:-4}"
PLANTS_PER_NODE="${PLANTS_PER_NODE:-52}"
HEAD_PLANTS="${HEAD_PLANTS:-44}"
EVAL_PLANTS="${EVAL_PLANTS:-52}"
BASE_PORT="${BASE_PORT:-5560}"
RAY_PORT="${RAY_PORT:-6379}"
SEED="${SEED:-0}"
RUN_TAG="${RUN_TAG:-v3}"
PROFILE="${PROFILE:-full}"
EXTRA_TRAIN_ARGS="${EXTRA_TRAIN_ARGS:-}"

LAUNCH="${LAUNCH:-yhrun}"
mapfile -t NODES < <(yhcontrol show hostnames "${SLURM_JOB_NODELIST}" 2>/dev/null \
  || scontrol show hostnames "${SLURM_JOB_NODELIST}")
if (( ${#NODES[@]} < TRAIN_NODES + 1 )); then
  echo "需要 $((TRAIN_NODES + 1)) 个节点，只分到 ${#NODES[@]} 个" >&2
  exit 1
fi
HEAD="${NODES[0]}"
EVAL_NODE="${NODES[$TRAIN_NODES]}"
JOB_DIR="${RUN_ROOT}/job_${SLURM_JOB_ID:-local}"
TRAIN_REG="${JOB_DIR}/plants/train"
EVAL_REG="${JOB_DIR}/plants/eval"
mkdir -p "${TRAIN_REG}" "${EVAL_REG}"

in_image() {
  local node="$1"; shift
  "${LAUNCH}" -N1 -n1 -w "${node}" apptainer exec --bind /fs2 "${DINA_SIF}" \
    env PYTHONPATH="${FC_ROOT}" "$@"
}

# 1) Plants on every node, bound to 0.0.0.0 and registered as host:port.
for i in $(seq 0 $((TRAIN_NODES - 1))); do
  node="${NODES[$i]}"
  count="${PLANTS_PER_NODE}"
  [[ "${node}" == "${HEAD}" ]] && count="${HEAD_PLANTS}"
  in_image "${node}" python -m projects.exl_50u.dina_control.multinode plants \
    --count "${count}" --base-port "${BASE_PORT}" --bind 0.0.0.0 \
    --host "${node}" --registry "${TRAIN_REG}" --hold &
done
in_image "${EVAL_NODE}" python -m projects.exl_50u.dina_control.multinode plants \
  --count "${EVAL_PLANTS}" --base-port "${BASE_PORT}" --bind 0.0.0.0 \
  --host "${EVAL_NODE}" --registry "${EVAL_REG}" --hold &

python3 -m projects.exl_50u.dina_control.multinode wait --registry "${TRAIN_REG}" \
  --nodes "${TRAIN_NODES}" --timeout 1800
python3 -m projects.exl_50u.dina_control.multinode wait --registry "${EVAL_REG}" \
  --nodes 1 --timeout 1800

# 2) Ray cluster over the training nodes. Env runners may land on any node;
#    each one connects to its plant by host:port from the registry.
in_image "${HEAD}" ray start --head --port "${RAY_PORT}" --num-cpus 56 --block &
sleep 20
for i in $(seq 1 $((TRAIN_NODES - 1))); do
  in_image "${NODES[$i]}" ray start --address "${HEAD}:${RAY_PORT}" --num-cpus 56 --block &
done
sleep 20

# 3) Training on the head node. Validation is offline (eval node below).
RUN_DIR_FILE="${JOB_DIR}/run_dir.txt"
in_image "${HEAD}" env RAY_ADDRESS="${HEAD}:${RAY_PORT}" DINA_EVAL_MODE=offline \
  DINA_PLANT_ENDPOINTS="@${TRAIN_REG}" DINA_RUN_DIR_FILE="${RUN_DIR_FILE}" \
  python -m projects.exl_50u.dina_control.train --profile "${PROFILE}" --seed "${SEED}" \
  --run-tag "${RUN_TAG}" --plant-endpoints "@${TRAIN_REG}" ${EXTRA_TRAIN_ARGS} &
TRAIN_PID=$!

# 4) Eval node: watch checkpoints of this run and validate them in parallel.
for _ in $(seq 1 180); do [[ -s "${RUN_DIR_FILE}" ]] && break; sleep 10; done
RUN_DIR="$(cat "${RUN_DIR_FILE}")"
in_image "${EVAL_NODE}" python -m projects.exl_50u.dina_control.eval_watcher \
  --run-dir "${RUN_DIR}" --endpoints "@${EVAL_REG}" --grid-every 5 &

wait "${TRAIN_PID}"
touch "${RUN_DIR}/STOP"
wait
