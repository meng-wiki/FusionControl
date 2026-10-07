#!/usr/bin/env bash
# After multi-start checkpoints exist: S1, scale calibration, M1, then full M and B1.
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
    DINA_INITIAL_CHECKPOINT DINA_OBS_VERSION DINA_PHYSICS_DR || true

echo "===== $(date -Is) S1 ====="
DINA_PLANT_MODE=native DINA_NUM_PLANTS=4 \
    "$PY" -m projects.exl_50u.dina_control.smoke_pipeline --tier s1 --keep

echo "===== $(date -Is) obs scale from 0714/best_eval ====="
if ! "$PY" -m projects.exl_50u.dina_control.calib_obs_scale \
        --model-path "$POLICY_0714" --port 5560 --max-steps 200; then
    echo "policy calibration failed; keeping the simulation-current scales"
fi

echo "===== $(date -Is) M1 ====="
DINA_CURRICULUM_START=0.5 DINA_PLANT_MODE=native DINA_NUM_PLANTS=32 \
    "$PY" -m projects.exl_50u.dina_control.train \
        --profile medium --seed 0 --run-tag m1 \
        --curriculum fixed --physics-dr off --start-ms 700 \
        --horizon 200,200 --num-plants 32 \
        --obs-version v2 --target-mode mixed --num-iters 30

M1DIR="$(ls -td "$ROOT"/projects/exl_50u/dina_control/results/DINA_RAY/m1_s0_* | head -1)"
echo "M1 dir $M1DIR"
"$PY" - << PY
import csv, sys
from pathlib import Path
run = Path("$M1DIR")
progress = max(run.rglob("progress.csv"), key=lambda p: p.stat().st_size)
rows = list(csv.DictReader(progress.open()))
def num(row, key):
    try:
        return float(row.get(key) or "nan")
    except ValueError:
        return float("nan")
scores = []
for row in rows:
    length = max(num(row, "env_runners/episode_len_mean"), 1.0)
    scores.append(num(row, "env_runners/episode_return_mean") / length * 100.0)
last = scores[-1]
vf = num(rows[-1], "info/learner/default_policy/learner_stats/vf_explained_var")
length = num(rows[-1], "env_runners/episode_len_mean")
up = last >= scores[min(9, len(scores) - 1)]
ok = last >= 55.0 and vf > 0.5 and length >= 160.0 and up
print(f"M1 iters={len(scores)} per_step={last:.2f} vf={vf:.3f} len={length:.1f} up={up} ok={ok}")
sys.exit(0 if ok else 1)
PY

echo "===== $(date -Is) M1 pseudo-test ====="
"$PY" - << PY
import os, sys
from pathlib import Path
os.environ["DINA_PLANT_MODE"] = "native"
from projects.exl_50u.dina_control.evaluate_suite import run_suite
from projects.exl_50u.dina_control.profiles import build_config
run = Path("$M1DIR")
ckpt = run / "best"
if not (ckpt / "policies").is_dir():
    found = [p for p in run.rglob("checkpoint_*") if (p / "policies").is_dir()]
    ckpt = max(found, key=lambda p: p.stat().st_mtime)
cfg = build_config("medium", seed=0, run_tag="m1eval", start_plants=False, record=False,
                   obs_version="v2", target_mode="mixed", physics_dr="off", start_ms="700")
rows = run_suite(cfg, ckpt, split="val", max_steps=200, eval_seeds=[0], limit=2,
                 port=5560, plant_mode="native")
for row in rows:
    print(row["target_mode"], row.get("ip_scale"), "survived", row["survived"],
          "mae", round(float(row["mae_ip_rel"]), 4), "steps", row["steps"])
table = rows[0]
anchored = rows[1]
ok = (int(table["survived"]) == 1 and float(table["mae_ip_rel"]) < 0.08
      and int(anchored["survived"]) == 1 and float(anchored["mae_ip_rel"]) < 0.10)
sys.exit(0 if ok else 1)
PY

echo "===== $(date -Is) full training ====="
unset DINA_CURRICULUM_START
for seed in 0 1 2 3 4; do
    echo "----- $(date -Is) main seed $seed -----"
    DINA_PLANT_MODE=native DINA_NUM_PLANTS=32 \
        "$PY" -m projects.exl_50u.dina_control.train \
            --profile full --seed "$seed" --run-tag main \
            --obs-version v2 --target-mode mixed --physics-dr client,vs_pid \
            --start-ms 660,680,700,720,740 --curriculum perf --horizon 200,500 \
            --num-plants 32
done
for seed in 0 1 2 3 4; do
    echo "----- $(date -Is) b1 seed $seed -----"
    DINA_PLANT_MODE=native DINA_NUM_PLANTS=32 \
        "$PY" -m projects.exl_50u.dina_control.train \
            --profile full --seed "$seed" --run-tag b1 \
            --obs-version v1 --target-mode table --physics-dr off \
            --start-ms 700 --curriculum off --horizon 200,200 \
            --num-plants 32
done
echo "===== $(date -Is) campaign done ====="
