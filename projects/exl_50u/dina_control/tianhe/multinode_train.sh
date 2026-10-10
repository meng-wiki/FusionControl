#!/bin/bash
# Multi-node layout for Tianhe TH-eX (plan section 7). Validated on debug6 with
# 2 nodes (TRAIN_NODES=2, eval plants sharing the last node).
#
# Layout: the first node is the Ray head (learner + some plants), the next
# TRAIN_NODES-1 nodes are Ray workers with plants. Eval plants + eval_watcher
# run on an extra node when the job has one, otherwise on the last training
# node on EVAL_BASE_PORT (EVAL_PLANTS=0 turns the eval node off).
#
# Every step runs inside the Apptainer image with --cleanenv; DINA_*, RAY_*,
# PYTHONPATH and the thread variables are passed in explicitly. Plants and the
# processes that use them stay in their own long-lived exec (--hold / --block):
# when an exec exits its image mount goes away and leftover plants keep their
# ports but fail on RESET.
#
# Submit from a login shell WITHOUT DINA_* set (yhbatch copies the environment):
#   DINA_SIF=/fs2/.../dina_runtime.sif RUN_ROOT=/fs2/.../runs FC_ROOT=/fs2/.../fusioncontrol \
#   DINA_PLANT_ROOT=/fs2/.../plant_root \
#     yhbatch -N 5 -p cp6 projects/exl_50u/dina_control/tianhe/multinode_train.sh
# debug6 (max 2 nodes, 30 min):
#   TRAIN_NODES=2 PLANTS_PER_NODE=1 HEAD_PLANTS=1 EVAL_PLANTS=1 PROFILE=smoke-dina \
#   EXTRA_TRAIN_ARGS="--num-iters 1" ... yhbatch -N 2 -p debug6 -t 30 .../multinode_train.sh
# DINA_ENV_SH may point at a site script that is sourced first (module load,
# squashfuse, APPTAINER_TMPDIR, DINA_PLANT_PYTHON for core binding ...).
#SBATCH -J dina-v3
#SBATCH --exclusive

set -euo pipefail

if [[ -n "${DINA_ENV_SH:-}" ]]; then
  # shellcheck source=/dev/null
  source "${DINA_ENV_SH}"
fi
command -v apptainer >/dev/null 2>&1 || module add apptainer/1.3.6 >/dev/null 2>&1 || true

DINA_SIF="${DINA_SIF:-${SIF:-}}"
: "${DINA_SIF:?set DINA_SIF to the runtime image (.sif)}"
: "${RUN_ROOT:?set RUN_ROOT to a /fs2 directory shared by all nodes}"
FC_ROOT="${FC_ROOT:-$PWD}"
TRAIN_NODES="${TRAIN_NODES:-4}"
PLANTS_PER_NODE="${PLANTS_PER_NODE:-52}"
HEAD_PLANTS="${HEAD_PLANTS:-44}"
EVAL_PLANTS="${EVAL_PLANTS:-52}"
BASE_PORT="${BASE_PORT:-5560}"
EVAL_BASE_PORT="${EVAL_BASE_PORT:-5760}"
RAY_PORT="${RAY_PORT:-6379}"
RAY_CPUS="${RAY_CPUS:-56}"
RAY_HEAD_CPUS="${RAY_HEAD_CPUS:-${RAY_CPUS}}"
RAY_OBJECT_STORE="${RAY_OBJECT_STORE:-8000000000}"
SEED="${SEED:-0}"
RUN_TAG="${RUN_TAG:-v3}"
PROFILE="${PROFILE:-full}"
EXTRA_TRAIN_ARGS="${EXTRA_TRAIN_ARGS:-}"
EVAL_TIMEOUT="${EVAL_TIMEOUT:-0}"
LAUNCH="${LAUNCH:-yhrun}"

mapfile -t NODES < <(yhcontrol show hostnames "${SLURM_JOB_NODELIST}" 2>/dev/null \
  || scontrol show hostnames "${SLURM_JOB_NODELIST}")
if (( ${#NODES[@]} < TRAIN_NODES )); then
  echo "需要 ${TRAIN_NODES} 个训练节点，只分到 ${#NODES[@]} 个" >&2
  exit 1
fi
HEAD="${NODES[0]}"
TRAIN_LIST=("${NODES[@]:0:${TRAIN_NODES}}")
EVAL_NODE=""
EVAL_PORT0="${BASE_PORT}"
EVAL_SHARED=0
if (( EVAL_PLANTS > 0 )); then
  if (( ${#NODES[@]} > TRAIN_NODES )); then
    EVAL_NODE="${NODES[$TRAIN_NODES]}"
  else
    EVAL_NODE="${NODES[$((TRAIN_NODES - 1))]}"
    EVAL_PORT0="${EVAL_BASE_PORT}"
    EVAL_SHARED=1
  fi
fi
JOB_ID="${SLURM_JOB_ID:-local}"
JOB_DIR="${RUN_ROOT}/job_${JOB_ID}"
TRAIN_REG="${JOB_DIR}/plants/train"
EVAL_REG="${JOB_DIR}/plants/eval"
LOG_DIR="${JOB_DIR}/logs"
RAY_TMP="/tmp/ray_${USER}_${JOB_ID}"
PLANT_LOGS="/tmp/dina_plants_${JOB_ID}"
mkdir -p "${TRAIN_REG}" "${EVAL_REG}" "${LOG_DIR}"
cat > "${JOB_DIR}/portcheck.py" << 'PY'
import pathlib
ports = []
for name in ("tcp", "tcp6"):
    path = pathlib.Path("/proc/net") / name
    if not path.exists():
        continue
    for line in path.read_text().splitlines()[1:]:
        parts = line.split()
        if len(parts) < 4 or parts[3] != "0A":
            continue
        port = int(parts[1].rsplit(":", 1)[1], 16)
        if 5560 <= port <= 5599 or 5760 <= port <= 5799 or port in (6379, 6380, 6381):
            ports.append(port)
print(sorted(set(ports)) or "无")
PY
export PYTHONPATH="${FC_ROOT}" DINA_PLANT_LOG_DIR="${PLANT_LOGS}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" \
  OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export APPTAINERENV_PYTHONNOUSERSITE=1

image_env() {
  local v
  IMAGE_ENV=()
  for v in $(compgen -e); do
    case "$v" in
      DINA_*|RAY_*|PYTHONPATH|OMP_NUM_THREADS|MKL_NUM_THREADS|OPENBLAS_NUM_THREADS)
        IMAGE_ENV+=(--env "$v=${!v}") ;;
    esac
  done
}

# Run a command in the image on this node.
here() {
  image_env
  apptainer exec --cleanenv --bind /fs2 "${IMAGE_ENV[@]}" --pwd "${FC_ROOT}" "${DINA_SIF}" "$@"
}

# Run a command in the image on another node of the allocation. --overlap lets
# the long-lived steps share a node; --cpu-bind=none keeps the step (and every
# plant under it) from being pinned to the single CPU of a one-task step.
on_node() {
  local node="$1"; shift
  image_env
  "${LAUNCH}" -N1 -n1 -w "${node}" --overlap --cpu-bind=none \
    apptainer exec --cleanenv --bind /fs2 "${IMAGE_ENV[@]}" --pwd "${FC_ROOT}" "${DINA_SIF}" "$@"
}

node_ip() {
  getent hosts "$1" | awk '{print $1; exit}'
}

BG_PIDS=()
cleanup() {
  set +e
  echo "== 清理前端口 $(date)"
  for node in "${NODES[@]}"; do
    "${LAUNCH}" -N1 -n1 -w "${node}" --overlap bash -c \
      "echo -- \$(hostname); python3 ${JOB_DIR}/portcheck.py" || true
  done
  echo "== 清理 $(date)"
  kill "${BG_PIDS[@]}" 2>/dev/null
  for node in "${NODES[@]}"; do
    "${LAUNCH}" -N1 -n1 -w "${node}" --overlap bash -c \
      "pkill -u \$USER -f '[r]aylet'; pkill -u \$USER -f '[g]cs_server'; pkill -u \$USER -f '[p]lant_server.py'; rm -rf ${RAY_TMP}; true" \
      || true
  done
  sleep 5
  for node in "${NODES[@]}"; do
    "${LAUNCH}" -N1 -n1 -w "${node}" --overlap bash -c \
      "echo -- \$(hostname) 清理后; python3 ${JOB_DIR}/portcheck.py" || true
  done
}
trap cleanup EXIT INT TERM

echo "== job ${JOB_ID}: train ${TRAIN_LIST[*]}  eval ${EVAL_NODE:-无}$( ((EVAL_SHARED)) && echo "（共用，端口 ${EVAL_PORT0}+）")"

# 0) Leftovers of earlier jobs on these nodes hold the ports with a dead mount.
for node in "${NODES[@]}"; do
  "${LAUNCH}" -N1 -n1 -w "${node}" --overlap bash -c \
    "pkill -u \$USER -f '[r]aylet'; pkill -u \$USER -f '[g]cs_server'; pkill -u \$USER -f '[p]lant_server.py'; true" \
    >/dev/null 2>&1 || true
done

# 1) Plants on every training node, bound to 0.0.0.0 and registered as host:port.
for node in "${TRAIN_LIST[@]}"; do
  count="${PLANTS_PER_NODE}"
  [[ "${node}" == "${HEAD}" ]] && count="${HEAD_PLANTS}"
  host_ip="$(node_ip "${node}")"
  [[ -n "${host_ip}" ]] || { echo "无法解析 ${node} 的地址" >&2; exit 1; }
  on_node "${node}" python -m projects.exl_50u.dina_control.multinode plants \
    --count "${count}" --base-port "${BASE_PORT}" --bind 0.0.0.0 \
    --host "${host_ip}" --registry "${TRAIN_REG}" --hold > "${LOG_DIR}/plants_${node}.log" 2>&1 &
  BG_PIDS+=($!)
done
here python -m projects.exl_50u.dina_control.multinode wait --registry "${TRAIN_REG}" \
  --nodes "${TRAIN_NODES}" --timeout 1800
# A shared eval node gets its plants after the training group, which clears the node first.
if [[ -n "${EVAL_NODE}" ]]; then
  keep=(); ((EVAL_SHARED)) && keep=(--keep-existing)
  host_ip="$(node_ip "${EVAL_NODE}")"
  [[ -n "${host_ip}" ]] || { echo "无法解析 ${EVAL_NODE} 的地址" >&2; exit 1; }
  on_node "${EVAL_NODE}" python -m projects.exl_50u.dina_control.multinode plants \
    --count "${EVAL_PLANTS}" --base-port "${EVAL_PORT0}" --bind 0.0.0.0 \
    --host "${host_ip}" --registry "${EVAL_REG}" --hold "${keep[@]}" \
    > "${LOG_DIR}/plants_eval_${EVAL_NODE}.log" 2>&1 &
  BG_PIDS+=($!)
  here python -m projects.exl_50u.dina_control.multinode wait --registry "${EVAL_REG}" \
    --nodes 1 --timeout 1800
fi

# 2) Ray cluster over the training nodes. Env runners may land on any node;
#    each one connects to its plant by host:port from the registry.
HEAD_IP="$(node_ip "${HEAD}")"
# --include-dashboard / --temp-dir 只能给 head。worker 带 --include-dashboard 会直接退出。
RAY_COMMON=(--num-gpus 0 --object-store-memory "${RAY_OBJECT_STORE}"
            --node-manager-port 6380 --object-manager-port 6381
            --min-worker-port 10002 --max-worker-port 10999 --block)
on_node "${HEAD}" ray start --head --node-ip-address "${HEAD_IP}" --port "${RAY_PORT}" \
  --num-cpus "${RAY_HEAD_CPUS}" --include-dashboard=false --temp-dir "${RAY_TMP}" \
  "${RAY_COMMON[@]}" > "${LOG_DIR}/ray_head.log" 2>&1 &
BG_PIDS+=($!)
export RAY_ADDRESS="${HEAD_IP}:${RAY_PORT}"
for _ in $(seq 60); do
  here ray status --address "${RAY_ADDRESS}" >/dev/null 2>&1 && break
  sleep 2
done
for node in "${TRAIN_LIST[@]:1}"; do
  on_node "${node}" ray start --address "${RAY_ADDRESS}" --node-ip-address "$(node_ip "${node}")" \
    --num-cpus "${RAY_CPUS}" "${RAY_COMMON[@]}" > "${LOG_DIR}/ray_${node}.log" 2>&1 &
  BG_PIDS+=($!)
done
alive=0
for _ in $(seq 90); do
  alive=$(here python -c "import ray; ray.init(logging_level='ERROR'); print('ALIVE', sum(1 for n in ray.nodes() if n['Alive']))" 2>/dev/null | awk '/^ALIVE /{v=$2} END{print v}' || true)
  [[ "${alive}" == "${TRAIN_NODES}" ]] && break
  sleep 2
done
echo "== Ray 存活节点 ${alive}/${TRAIN_NODES}（${RAY_ADDRESS}）"
[[ "${alive}" == "${TRAIN_NODES}" ]] || exit 1

# 3) Training on the head node. Validation is offline (eval node below).
RUN_DIR_FILE="${JOB_DIR}/run_dir.txt"
rm -f "${RUN_DIR_FILE}"
on_node "${HEAD}" env DINA_EVAL_MODE=offline DINA_PLANT_ENDPOINTS="@${TRAIN_REG}" \
  DINA_RUN_DIR_FILE="${RUN_DIR_FILE}" \
  python -m projects.exl_50u.dina_control.train --profile "${PROFILE}" --seed "${SEED}" \
  --run-tag "${RUN_TAG}" --plant-endpoints "@${TRAIN_REG}" ${EXTRA_TRAIN_ARGS} \
  > "${LOG_DIR}/train.log" 2>&1 &
TRAIN_PID=$!

# 4) Eval node: watch checkpoints of this run and validate them in parallel.
# EVAL_WATCHER=0 只登记评估 plant、不跑套件（套件单回合最长约 25 min，冒烟作业放不下）。
WATCH_PID=""
if [[ -n "${EVAL_NODE}" && "${EVAL_WATCHER:-1}" != "0" ]]; then
  for _ in $(seq 1 180); do
    [[ -s "${RUN_DIR_FILE}" ]] && break
    kill -0 "${TRAIN_PID}" 2>/dev/null || break
    sleep 10
  done
  if [[ -s "${RUN_DIR_FILE}" ]]; then
    RUN_DIR="$(cat "${RUN_DIR_FILE}")"
    watch=(python -m projects.exl_50u.dina_control.eval_watcher
           --run-dir "${RUN_DIR}" --endpoints "@${EVAL_REG}" --profile "${PROFILE}" --grid-every 5)
    ((EVAL_TIMEOUT > 0)) && watch=(timeout "${EVAL_TIMEOUT}" "${watch[@]}")
    on_node "${EVAL_NODE}" "${watch[@]}" > "${LOG_DIR}/eval_watcher.log" 2>&1 &
    WATCH_PID=$!
  fi
fi

rc=0
wait "${TRAIN_PID}" || rc=$?
echo "== 训练结束 rc=${rc} $(date)"
if [[ -s "${RUN_DIR_FILE}" ]]; then
  touch "$(cat "${RUN_DIR_FILE}")/STOP"
fi
[[ -n "${WATCH_PID}" ]] && { wait "${WATCH_PID}" || true; }
exit "${rc}"
