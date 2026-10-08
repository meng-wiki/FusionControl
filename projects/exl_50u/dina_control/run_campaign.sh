#!/usr/bin/env bash
# S0, S1+, M0, then M1'/M2/M3. Full training waits for APPROVE_FULL.
set -euo pipefail

ROOT="/home/nkuai/data/workarea/FusionControl"
PY="/home/nkuai/.venv-dina/bin/python"
DONE="/tmp/dina_ckpt_multistart.done"
POLICY_0714="$ROOT/projects/exl_50u/dina_control/results/DINA_RAY/EXL_50U_DINA_RL_ray_trainer_20260927_0714/best_eval"
LOGDIR="$ROOT/projects/exl_50u/dina_control/results/DINA_RAY/campaign"
mkdir -p "$LOGDIR"
exec > >(tee -a "$LOGDIR/campaign.log") 2>&1

echo "===== $(date -Is) wait for checkpoints ====="
while [[ ! -f "$DONE" ]]; do
    sleep 20
done
if ! grep -qx 'OK' "$DONE"; then
    echo "checkpoint generation did not succeed: $(cat "$DONE")"
    exit 1
fi

cd "$ROOT"
export PYTHONUNBUFFERED=1
unset DINA_NUM_ITERS DINA_CURRICULUM_FILE DINA_CURRICULUM_START DINA_RUN_DIR \
    DINA_INITIAL_CHECKPOINT DINA_OBS_VERSION DINA_PHYSICS_DR DINA_RESIDUAL \
    DINA_INIT_CS_V DINA_PID_GAINS DINA_RESIDUAL_SCALE || true

latest_run() {
    local tag="$1"
    find "$ROOT/projects/exl_50u/dina_control/results/DINA_RAY" -maxdepth 1 -type d -name "${tag}_*" \
        -printf '%T@ %p\n' | sort -n | tail -1 | awk '{print $2}'
}

progress_of() {
    echo "$1/checkpoints/tune/trial-0/progress.csv"
}

checkpoint_of() {
    local run="$1"
    if [[ -d "$run/best_monitor" ]]; then
        echo "$run/best_monitor"
        return
    fi
    find "$run/checkpoints" -name rllib_checkpoint.json -printf '%T@ %h\n' | sort -n | tail -1 | awk '{print $2}'
}

train_m1() {
    local tag="$1"
    shift
    DINA_CURRICULUM_START=0.5 DINA_PLANT_MODE=native DINA_NUM_PLANTS=32 \
        "$PY" -m projects.exl_50u.dina_control.train \
            --profile medium --seed 0 --run-tag "$tag" --num-iters 10 \
            --physics-dr off --start-ms 700 --horizon 200,200 --curriculum fixed \
            --target-mode mixed --ip-rate-max "$RATE" "$@"
}

FROM="${CAMPAIGN_FROM:-all}"

if [[ "$FROM" == "all" ]]; then
echo "===== $(date -Is) S0 ====="
DINA_PLANT_MODE=surrogate "$PY" -m projects.exl_50u.dina_control.smoke_pipeline --tier s0

echo "===== $(date -Is) S1+ ====="
DINA_PLANT_MODE=native DINA_NUM_PLANTS=4 \
    "$PY" -m projects.exl_50u.dina_control.smoke_pipeline --tier s1 --keep
DINA_CURRICULUM_START=0.5 DINA_PLANT_MODE=native DINA_NUM_PLANTS=4 \
    "$PY" -m projects.exl_50u.dina_control.train \
        --profile smoke-dina --seed 0 --run-tag s1_residual --num-iters 2 \
        --residual pid --physics-dr off --start-ms 700 --horizon 200,200 --curriculum fixed
DINA_CURRICULUM_START=0.5 DINA_PLANT_MODE=native DINA_NUM_PLANTS=4 \
    "$PY" -m projects.exl_50u.dina_control.train \
        --profile smoke-dina --seed 0 --run-tag s1_bias --num-iters 2 \
        --init-cs-v -300 --physics-dr off --start-ms 700 --horizon 200,200 --curriculum fixed

echo "===== $(date -Is) M0 ====="
"$PY" -m projects.exl_50u.dina_control.probes
RATE="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["ip_rate_max_kA_per_ms"])' "$LOGDIR/pid_gains.json")"
METHOD_A="$("$PY" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["method_a"]))' "$LOGDIR/pid_gains.json")"
GAINS="$LOGDIR/pid_gains.json"
fi

if [[ "$FROM" == "m1" ]]; then
    echo "===== $(date -Is) resume at M1 ====="
    RATE="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["ip_rate_max_kA_per_ms"])' "$LOGDIR/pid_gains.json")"
    METHOD_A="$("$PY" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["method_a"]))' "$LOGDIR/pid_gains.json")"
    GAINS="$LOGDIR/pid_gains.json"
fi

echo "===== $(date -Is) M1-A/B/C ====="
if [[ "$METHOD_A" == "1" ]]; then
    train_m1 m1a --residual pid --pid-gains "$GAINS"
else
    echo "M0-PID had no passing gain; skipping method A"
fi
train_m1 m1b --init-cs-v -300
RUN_A="$(latest_run m1a)"
RUN_B="$(latest_run m1b)"
if [[ -n "${RUN_A:-}" ]] && ! "$PY" -m projects.exl_50u.dina_control.stage_gate --stage m1 --progress "$(progress_of "$RUN_A")"; then
    A_OK=0
else
    A_OK=1
fi
if [[ -z "${RUN_A:-}" ]]; then
    A_OK=0
fi
if ! "$PY" -m projects.exl_50u.dina_control.stage_gate --stage m1 --progress "$(progress_of "$RUN_B")"; then
    B_OK=0
else
    B_OK=1
fi

if [[ "$A_OK" == "0" && "$B_OK" == "0" ]]; then
    echo "===== $(date -Is) widened retry ====="
    if [[ "$METHOD_A" == "1" ]]; then
        train_m1 m1a_wide --residual pid --pid-gains "$GAINS" --residual-scale 400,40,30,30,60,60
        RUN_A="$(latest_run m1a_wide)"
        if "$PY" -m projects.exl_50u.dina_control.stage_gate --stage m1 --progress "$(progress_of "$RUN_A")"; then
            A_OK=1
        fi
    fi
    if [[ "$A_OK" == "0" ]]; then
        train_m1 m1b_wide --init-cs-v -450
        RUN_B="$(latest_run m1b_wide)"
        if "$PY" -m projects.exl_50u.dina_control.stage_gate --stage m1 --progress "$(progress_of "$RUN_B")"; then
            B_OK=1
        fi
    fi
fi

if [[ "$A_OK" == "0" && "$B_OK" == "0" ]]; then
    echo "===== $(date -Is) behavior clone fallback; stop ====="
    "$PY" -m projects.exl_50u.dina_control.behavior_clone --model-path "$POLICY_0714" --port 5560 || true
    exit 1
fi

if [[ "$A_OK" == "1" && "$B_OK" == "1" ]]; then
    WINNER="$("$PY" -m projects.exl_50u.dina_control.stage_gate --stage pick --progress "$(progress_of "$RUN_A")" --progress-b "$(progress_of "$RUN_B")")"
elif [[ "$A_OK" == "1" ]]; then
    WINNER="A"
else
    WINNER="B"
fi
echo "winner=$WINNER"
if [[ "$WINNER" == "A" ]]; then
    WIN_RUN="$RUN_A"
    if [[ "$WIN_RUN" == *wide* ]]; then
        PRIOR=(--residual pid --pid-gains "$GAINS" --residual-scale 400,40,30,30,60,60)
    else
        PRIOR=(--residual pid --pid-gains "$GAINS")
    fi
else
    WIN_RUN="$RUN_B"
    if [[ "$WIN_RUN" == *wide* ]]; then
        PRIOR=(--init-cs-v -450)
    else
        PRIOR=(--init-cs-v -300)
    fi
fi

echo "===== $(date -Is) M1-C reference ====="
if [[ "$WINNER" == "A" ]]; then
    train_m1 m1c --obs-version v1 --obs-blocks "" --target-mode table --residual pid --pid-gains "$GAINS"
else
    train_m1 m1c --obs-version v1 --obs-blocks "" --target-mode table "${PRIOR[@]}"
fi
RUN_C="$(latest_run m1c)"
"$PY" -m projects.exl_50u.dina_control.stage_gate --stage m1 \
    --progress "$(progress_of "$WIN_RUN")" --reference "$(progress_of "$RUN_C")"

echo "===== $(date -Is) continuation to 30 ====="
CKPT="$(checkpoint_of "$WIN_RUN")"
DINA_INITIAL_CHECKPOINT="$CKPT" DINA_CURRICULUM_START=0.5 DINA_PLANT_MODE=native DINA_NUM_PLANTS=32 \
    "$PY" -m projects.exl_50u.dina_control.train \
        --profile medium --seed 0 --run-tag m1cont --num-iters 20 \
        --physics-dr off --start-ms 700 --horizon 200,200 --curriculum fixed \
        --target-mode mixed --ip-rate-max "$RATE" "${PRIOR[@]}"
RUN_CONT="$(latest_run m1cont)"
DINA_PLANT_MODE=off "$PY" -m projects.exl_50u.dina_control.evaluate_suite \
    --split val --checkpoint "$(checkpoint_of "$RUN_CONT")" --plant-mode off \
    --profile medium --out "$LOGDIR/cont_val.csv"
"$PY" -m projects.exl_50u.dina_control.stage_gate --stage cont \
    --progress "$(progress_of "$RUN_CONT")" --episodes "$LOGDIR/cont_val.csv"

echo "===== $(date -Is) M2 ====="
unset DINA_INITIAL_CHECKPOINT
DINA_CURRICULUM_START=0.5 DINA_PLANT_MODE=native DINA_NUM_PLANTS=32 \
    "$PY" -m projects.exl_50u.dina_control.train \
        --profile medium --seed 0 --run-tag m2 --num-iters 30 \
        --physics-dr off --start-ms 700 --horizon 200,200 --curriculum fixed \
        --target-mode table --ip-rate-max "$RATE" "${PRIOR[@]}"
RUN_M2="$(latest_run m2)"
DINA_PLANT_MODE=off "$PY" -m projects.exl_50u.dina_control.evaluate_suite \
    --split grid --checkpoint "$(checkpoint_of "$RUN_CONT")" --plant-mode off \
    --profile medium --out "$LOGDIR/cont_grid.csv"
DINA_PLANT_MODE=off "$PY" -m projects.exl_50u.dina_control.evaluate_suite \
    --split grid --checkpoint "$(checkpoint_of "$RUN_M2")" --plant-mode off \
    --profile medium --out "$LOGDIR/m2_grid.csv"
"$PY" -m projects.exl_50u.dina_control.stage_gate --stage m2 \
    --episodes "$LOGDIR/m2_grid.csv" --other-episodes "$LOGDIR/cont_grid.csv"

echo "===== $(date -Is) M3 ====="
unset DINA_CURRICULUM_START DINA_INITIAL_CHECKPOINT
DINA_PLANT_MODE=native DINA_NUM_PLANTS=32 \
    "$PY" -m projects.exl_50u.dina_control.train \
        --profile medium --seed 0 --run-tag m3 --num-iters 40 \
        --physics-dr client,vs_pid --start-ms 660,680,700,720,740 --horizon 200,500 \
        --curriculum perf --target-mode mixed --ip-rate-max "$RATE" "${PRIOR[@]}"
RUN_M3="$(latest_run m3)"
DINA_PLANT_MODE=off "$PY" -m projects.exl_50u.dina_control.evaluate_suite \
    --split val --checkpoint "$(checkpoint_of "$RUN_M3")" --plant-mode off \
    --profile medium --out "$LOGDIR/m3_val.csv"
"$PY" -m projects.exl_50u.dina_control.stage_gate --stage m3 \
    --progress "$(progress_of "$RUN_M3")" --episodes "$LOGDIR/m3_val.csv"

if [[ ! -f "$LOGDIR/APPROVE_FULL" ]]; then
    echo "===== $(date -Is) M3 passed; waiting for APPROVE_FULL. Full training not started. ====="
    exit 0
fi
echo "APPROVE_FULL is present, but this plan stops before the 5x20h run."
exit 0
