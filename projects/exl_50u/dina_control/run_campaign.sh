#!/usr/bin/env bash
# 第三轮（v3）分阶段流程：S0 → S1 → M0（教师探针 + 蒸馏）→ M1''-C/T/BC（各 10 轮）
# → 续训到 30 轮 → M2 → M3 → 人工确认 → 完整训练。任何一步不通过就停。
#
# 目录约定：FusionControl/ 与 DINA/ 是同一父目录下的两个文件夹。
#   FC_ROOT   默认为本脚本向上三级（FusionControl 仓库根目录）
#   DINA_ROOT 默认为 $FC_ROOT/../DINA
#   PY        默认为 python3（建议指向装好依赖的 venv）
# 用法：
#   bash projects/exl_50u/dina_control/run_campaign.sh            # 从头跑
#   START_AT=m1 bash projects/exl_50u/dina_control/run_campaign.sh # 从某阶段续跑
# 阶段名：s0 s1 m0 m1 cont m2 m3 full
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FC_ROOT="${FC_ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
export DINA_ROOT="${DINA_ROOT:-$(cd "$FC_ROOT/.." && pwd)/DINA}"
PY="${PY:-python3}"
RESULTS="$SCRIPT_DIR/results/DINA_RAY"
LOGDIR="$RESULTS/campaign_v3"
NUM_PLANTS="${NUM_PLANTS:-32}"
START_AT="${START_AT:-s0}"
mkdir -p "$LOGDIR"
exec > >(tee -a "$LOGDIR/campaign.log") 2>&1

cd "$FC_ROOT"
export PYTHONUNBUFFERED=1
# DINA_RUN_DIR 是训练结果目录；绝不能留在 shell 里传给 plant（plant 会删除工作目录）。
unset DINA_RUN_DIR DINA_NUM_ITERS DINA_CURRICULUM_FILE DINA_CURRICULUM_START \
      DINA_INITIAL_CHECKPOINT DINA_OBS_VERSION DINA_PHYSICS_DR DINA_RESIDUAL || true
export DINA_PF34="${DINA_PF34:-1}"

ORDER=(s0 s1 m0 m1 cont m2 m3 full)
should_run() {
    local want="$1" seen=0
    for stage in "${ORDER[@]}"; do
        [[ "$stage" == "$START_AT" ]] && seen=1
        [[ "$stage" == "$want" ]] && { [[ "$seen" == 1 ]] && return 0 || return 1; }
    done
    return 1
}
banner() { echo "===== $(date -Is) $* ====="; }
latest_run() { ls -td "$RESULTS"/"$1"_s*_* 2>/dev/null | head -1; }
progress_of() { find "$1" -name progress.csv -size +0 | head -1; }
checkpoint_of() {
    local dir="$1"
    find "$dir/checkpoints" -maxdepth 4 -type d -name 'checkpoint_*' | sort | tail -1
}
json_get() { "$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))$2)" "$1"; }

COMMON=(--profile medium --seed 0 --num-plants "$NUM_PLANTS" --physics-dr off
        --start-ms 700 --horizon 200,200 --curriculum fixed)
train_stage() {   # train_stage <tag> <iters> [extra args...]
    local tag="$1" iters="$2"; shift 2
    DINA_CURRICULUM_START=0.5 DINA_PLANT_MODE=native \
        "$PY" -m projects.exl_50u.dina_control.train "${COMMON[@]}" \
            --run-tag "$tag" --num-iters "$iters" "$@"
}
eval_stage() {    # eval_stage <run_dir> <out.csv> <split> <max_steps> <limit> [extra]
    local run="$1" out="$2" split="$3" steps="$4" limit="$5"; shift 5
    "$PY" -m projects.exl_50u.dina_control.evaluate_suite --profile medium \
        --plant-mode off --run-dir "$run" --checkpoint "$(checkpoint_of "$run")" \
        --split "$split" --max-steps "$steps" --limit "$limit" \
        --ports "5560-$((5560 + NUM_PLANTS - 1))" --out "$out" "$@"
}
teacher_full_val() {  # 续训与 M3 伪测试的教师参照：与 eval_stage ... val 0 0 相同的设置
    local out="$LOGDIR/teacher_val_full.csv"
    [[ -s "$out" ]] && return 0
    banner "Teacher episodes on the full val suite"
    "$PY" -m projects.exl_50u.dina_control.evaluate_suite --profile medium --plant-mode off \
        --teacher --split val --max-steps 0 --limit 0 \
        --ports "5560-$((5560 + NUM_PLANTS - 1))" --out "$out"
}

if should_run s0; then
    banner S0
    DINA_PLANT_MODE=surrogate "$PY" -m projects.exl_50u.dina_control.smoke_pipeline --tier s0
fi

if should_run s1; then
    banner S1
    DINA_PLANT_MODE=native DINA_NUM_PLANTS=4 \
        "$PY" -m projects.exl_50u.dina_control.smoke_pipeline --tier s1 --keep
fi

if should_run m0; then
    banner "M0 teacher probes"
    DINA_PLANT_MODE=native "$PY" - <<PY
from projects.exl_50u.dina_control.default_ray import native_start
native_start(5560, $NUM_PLANTS)
PY
    "$PY" -m projects.exl_50u.dina_control.probes --ports "5560-$((5560 + NUM_PLANTS - 1))" \
        --out "$LOGDIR/m0_summary.json"
    banner "M0 behaviour cloning"
    if "$PY" -m projects.exl_50u.dina_control.bc_pretrain --out "$LOGDIR/bc" \
            --ports "5560-$((5560 + NUM_PLANTS - 1))"; then
        echo ok > "$LOGDIR/bc_ok"
    else
        rm -f "$LOGDIR/bc_ok"
        echo "BC 未通过验收，跳过 M1''-BC"
    fi
fi
RATE="$(json_get "$LOGDIR/m0_summary.json" "['ip_rate_max_kA_per_ms']" 2>/dev/null || echo 1.3)"
TEACHER_ARGS=(--residual teacher)
GATE_ARGS=()

if should_run m1; then
    banner "M1''-C reference (v1 observation, table target, teacher residual)"
    train_stage m1c 10 --obs-version v1 --target-mode table --ip-rate-max "$RATE" "${TEACHER_ARGS[@]}"
    RUN_C="$(latest_run m1c)"
    eval_stage "$RUN_C" "$LOGDIR/m1c_val.csv" val 200 3
    banner "Teacher episodes for the gate"
    "$PY" -m projects.exl_50u.dina_control.evaluate_suite --profile medium --plant-mode off \
        --teacher --split val --max-steps 200 --limit 3 \
        --ports "5560-$((5560 + NUM_PLANTS - 1))" --out "$LOGDIR/teacher_val.csv"

    banner "M1''-T teacher residual"
    train_stage m1t 10 --obs-version v2 --target-mode mixed --ip-rate-max "$RATE" "${TEACHER_ARGS[@]}"
    RUN_T="$(latest_run m1t)"
    eval_stage "$RUN_T" "$LOGDIR/m1t_val.csv" val 200 3
    T_OK=0
    "$PY" -m projects.exl_50u.dina_control.stage_gate --stage m1 \
        --progress "$(progress_of "$RUN_T")" --reference "$(progress_of "$RUN_C")" \
        --episodes "$LOGDIR/m1t_val.csv" --ref-episodes "$LOGDIR/m1c_val.csv" \
        --teacher-episodes "$LOGDIR/teacher_val.csv" && T_OK=1 || true

    BC_OK=0
    if [[ -f "$LOGDIR/bc_ok" ]]; then
        banner "M1''-BC distilled student"
        train_stage m1bc 10 --obs-version v2 --target-mode mixed --ip-rate-max "$RATE" \
            --init-from-bc "$LOGDIR/bc/student.pt"
        RUN_BC="$(latest_run m1bc)"
        eval_stage "$RUN_BC" "$LOGDIR/m1bc_val.csv" val 200 3
        "$PY" -m projects.exl_50u.dina_control.stage_gate --stage m1 \
            --progress "$(progress_of "$RUN_BC")" --reference "$(progress_of "$RUN_C")" \
            --episodes "$LOGDIR/m1bc_val.csv" --ref-episodes "$LOGDIR/m1c_val.csv" \
            --teacher-episodes "$LOGDIR/teacher_val.csv" && BC_OK=1 || true
    fi
    if [[ "$T_OK" == 0 && "$BC_OK" == 0 ]]; then
        banner "M1'' 两种方式都未通过，停止（见 训练说明.md 的回退方案）"
        exit 1
    fi
    if [[ "$T_OK" == 1 && "$BC_OK" == 1 ]]; then
        WINNER="$("$PY" -m projects.exl_50u.dina_control.stage_gate --stage pick \
            --progress "$(progress_of "$RUN_T")" --progress-b "$(progress_of "$RUN_BC")" \
            --episodes "$LOGDIR/m1t_val.csv" --other-episodes "$LOGDIR/m1bc_val.csv")"
    elif [[ "$T_OK" == 1 ]]; then WINNER=A; else WINNER=B; fi
    if [[ "$WINNER" == A ]]; then echo "$RUN_T" > "$LOGDIR/winner_run"; echo teacher > "$LOGDIR/winner_kind"
    else echo "$RUN_BC" > "$LOGDIR/winner_run"; echo bc > "$LOGDIR/winner_kind"; fi
    echo "winner=$(cat "$LOGDIR/winner_kind") $(cat "$LOGDIR/winner_run")"
fi

WIN_KIND="$(cat "$LOGDIR/winner_kind" 2>/dev/null || echo teacher)"
if [[ "$WIN_KIND" == teacher ]]; then PRIOR=(--residual teacher); else PRIOR=(); fi

if should_run cont; then
    banner "Continuation to 30 iterations"
    WIN_RUN="$(cat "$LOGDIR/winner_run")"
    DINA_INITIAL_CHECKPOINT="$(checkpoint_of "$WIN_RUN")" \
        train_stage m1cont 20 --obs-version v2 --target-mode mixed --ip-rate-max "$RATE" "${PRIOR[@]}"
    RUN_CONT="$(latest_run m1cont)"
    eval_stage "$RUN_CONT" "$LOGDIR/cont_val.csv" val 0 0
    eval_stage "$RUN_CONT" "$LOGDIR/cont_grid.csv" grid 500 0
    teacher_full_val
    "$PY" -m projects.exl_50u.dina_control.stage_gate --stage cont \
        --progress "$(progress_of "$RUN_CONT")" --episodes "$LOGDIR/cont_val.csv" \
        --teacher-episodes "$LOGDIR/teacher_val_full.csv"
fi

if should_run m2; then
    banner "M2 table-target control"
    if [[ "$WIN_KIND" == bc ]]; then PRIOR_M2=(--init-from-bc "$LOGDIR/bc/student.pt"); else PRIOR_M2=("${PRIOR[@]}"); fi
    train_stage m2 30 --obs-version v2 --target-mode table --ip-rate-max "$RATE" "${PRIOR_M2[@]}"
    RUN_M2="$(latest_run m2)"
    eval_stage "$RUN_M2" "$LOGDIR/m2_grid.csv" grid 500 0
    "$PY" -m projects.exl_50u.dina_control.stage_gate --stage m2 \
        --episodes "$LOGDIR/m2_grid.csv" --other-episodes "$LOGDIR/cont_grid.csv"
fi

if should_run m3; then
    banner "M3 full setting (perf curriculum, physics DR incl. dina overrides, multi-start, 500 steps)"
    if [[ "$WIN_KIND" == bc ]]; then PRIOR_M3=(--init-from-bc "$LOGDIR/bc/student.pt"); else PRIOR_M3=("${PRIOR[@]}"); fi
    DINA_PLANT_MODE=native "$PY" -m projects.exl_50u.dina_control.train \
        --profile medium --seed 0 --num-plants "$NUM_PLANTS" --run-tag m3 --num-iters 40 \
        --obs-version v2 --target-mode mixed --ip-rate-max "$RATE" \
        --physics-dr client,vs_pid,dina --start-ms 660,680,700,720,740 \
        --curriculum perf --horizon 200,500 "${PRIOR_M3[@]}"
    RUN_M3="$(latest_run m3)"
    eval_stage "$RUN_M3" "$LOGDIR/m3_val.csv" val 0 0
    teacher_full_val
    "$PY" -m projects.exl_50u.dina_control.stage_gate --stage m3 \
        --progress "$(progress_of "$RUN_M3")" --episodes "$LOGDIR/m3_val.csv" \
        --teacher-episodes "$LOGDIR/teacher_val_full.csv"
fi

if should_run full; then
    if [[ ! -f "$LOGDIR/APPROVE_FULL" ]]; then
        banner "M1–M3 已通过。人工确认后执行：touch $LOGDIR/APPROVE_FULL，再用 START_AT=full 续跑"
        exit 0
    fi
    banner "Full training (about 20 h per run)"
    if [[ "$WIN_KIND" == bc ]]; then PRIOR_FULL=(--init-from-bc "$LOGDIR/bc/student.pt"); else PRIOR_FULL=("${PRIOR[@]}"); fi
    for seed in 0 1 2 3 4; do
        DINA_PLANT_MODE=native "$PY" -m projects.exl_50u.dina_control.train --require-clean \
            --profile full --seed "$seed" --num-plants "$NUM_PLANTS" --run-tag main \
            --obs-version v2 --target-mode mixed --ip-rate-max "$RATE" \
            --physics-dr client,vs_pid,dina --start-ms 660,680,700,720,740 \
            --curriculum perf --horizon 200,500 "${PRIOR_FULL[@]}"
    done
    for seed in 0 1 2 3 4; do
        DINA_PLANT_MODE=native "$PY" -m projects.exl_50u.dina_control.train --require-clean \
            --profile full --seed "$seed" --num-plants "$NUM_PLANTS" --run-tag b1 \
            --obs-version v1 --target-mode table --physics-dr off --start-ms 700 \
            --curriculum off --horizon 200,200 --residual teacher
    done
    banner "campaign done"
fi
