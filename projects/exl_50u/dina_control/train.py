"""Train a DINA policy. This wraps the existing Ray runner and records run_meta.json."""
from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path

from fusion_control.system.base_system import UnitSystem

from .dina_simulator import DinaSimulator
from .engine_factory import make_engine
from .profiles import build_config


def run_training(config):
    """Train with the given config and write diagnostic figures afterwards."""
    config.simulator.engine = make_engine(
        config, port=getattr(config.predictor, "port", None), shot=int(config.predictor.shot))
    simulator = DinaSimulator(name="DINA", config=config.simulator)
    system = UnitSystem(
        name="EXL_50U_DINA_RL",
        simulator=simulator,
        config=config.system,
    )
    artifact = system.train_controller(config.trainer)
    if os.environ.get("DINA_SKIP_FINAL_ROLLOUT", "").strip().lower() in ("1", "true", "yes"):
        print("skip final plant rollout", flush=True)
        return artifact
    try:
        from .plot_diagnostics import write_diagnostics
        write_diagnostics(
            artifact,
            host=str(config.predictor.host),
            port=int(getattr(config, "socket_eval_port", None) or config.predictor.port or 0),
        )
    except Exception as exc:
        print(f"diagnostics failed: {exc}", flush=True)
    return artifact


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train EXL-50U DINA PPO")
    parser.add_argument("--profile", default="full",
                        choices=["smoke-surrogate", "smoke-dina", "medium", "full"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-tag", default="main")
    parser.add_argument("--obs-version", default=None, choices=["v1", "v2", "v3", "v4", "v5", "v6", "v7"],
                        help="默认 v7（28 维策略观测：Ip/Rmin/Rmax 积分，截断 ±5）")
    parser.add_argument("--obs-blocks", default=None, help="只对 v2 有效")
    parser.add_argument("--target-mode", default=None,
                        help="默认 two_phase（两段式随机目标 + 表 + 自身实验）")
    parser.add_argument("--ip-scale-l1", default=None)
    parser.add_argument("--physics-dr", default=None,
                        help="默认 client,vs_pid,dina；gated 课程按等级表逐级打开")
    parser.add_argument("--start-ms", default="660,680,700,720,740")
    parser.add_argument("--curriculum", default="linear_steps",
                        choices=["linear_steps", "gated", "perf", "linear", "off", "fixed"])
    parser.add_argument("--horizon", default=None, help="非 gated 课程的 base,full 步数")
    parser.add_argument("--action-bias", default=None, choices=["on", "off"],
                        help="起点单点反演电压偏置；v3 默认 on")
    parser.add_argument("--cutoff-ms", type=float, default=None, help="回合截停时刻，默认 1200")
    parser.add_argument("--eval-mode", default=None, choices=["offline", "sync", "off"],
                        help="offline：训练只存检查点，由评估节点 eval_watcher 验证")
    parser.add_argument("--plant-endpoints", default="",
                        help="多节点：host:port 列表或 @登记目录（multinode.py plants 写入）")
    parser.add_argument("--eval-endpoints", default="")
    parser.add_argument("--train-batch", type=int, default=None)
    parser.add_argument("--minibatch", type=int, default=None)
    parser.add_argument("--fragment", type=int, default=None,
                        help="默认 ceil(batch / runner 数)")
    parser.add_argument("--residual", default="none", choices=["none", "pid", "teacher"])
    parser.add_argument("--teacher-path", default="",
                        help="v1 教师策略目录（默认 results/DINA_RAY/..._0714/best_eval/policies/default_policy）")
    parser.add_argument("--init-from-bc", default="", help="bc_pretrain.py 输出的 student.pt")
    parser.add_argument("--pf34", default=None, choices=["on", "off"],
                        help="PF3/PF4 是否接通（RL 默认 on；off 复现校准接线）")
    parser.add_argument("--pid-gains", default="")
    parser.add_argument("--residual-scale", default="")
    parser.add_argument("--init-cs-v", type=float, default=None)
    parser.add_argument("--ip-rate-max", type=float, default=None)
    parser.add_argument("--require-clean", action="store_true")
    parser.add_argument("--train-shots", default="14488,14793,14794")
    parser.add_argument("--val-shot", type=int, default=14795)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--num-iters", type=int, default=None)
    parser.add_argument("--num-plants", type=int, default=None)
    parser.add_argument("--hidden", default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--no-plants", action="store_true",
                        help="Do not launch plant_server. surrogate and off still work.")
    return parser


def _export_env(args) -> None:
    """Options read by default_ray.get_config are passed through the environment."""
    pairs = {
        "DINA_PLANT_ENDPOINTS": args.plant_endpoints,
        "DINA_EVAL_ENDPOINTS": args.eval_endpoints,
        "DINA_TRAIN_BATCH": args.train_batch,
        "DINA_MINIBATCH": args.minibatch,
        "DINA_FRAGMENT": args.fragment,
        "DINA_EVAL_MODE": args.eval_mode,
        "DINA_CURRICULUM": args.curriculum,
    }
    for key, value in pairs.items():
        if value not in (None, ""):
            os.environ[key] = str(value)


def main(argv=None):
    args = _build_parser().parse_args(argv)
    _export_env(args)
    if args.require_clean:
        from .profiles import git_revision
        revision = git_revision()
        if revision.get("dirty"):
            raise SystemExit("FusionControl 工作区相对 HEAD 有改动，--require-clean 拒绝开训")
        from .default_ray import dina_root
        dina_rev = git_revision(dina_root())
        if dina_rev.get("dirty") or not dina_rev.get("head"):
            raise SystemExit(f"DINA 仓库 {dina_root()} 有改动或不是 git 仓库，--require-clean 拒绝开训")
    start_plants = (not args.no_plants and args.profile != "smoke-surrogate"
                    and not args.plant_endpoints)
    cfg = build_config(
        profile=args.profile,
        seed=args.seed,
        run_tag=args.run_tag,
        start_plants=start_plants,
        num_plants=args.num_plants,
        obs_version=args.obs_version,
        obs_blocks=args.obs_blocks,
        target_mode=args.target_mode,
        ip_scale_l1=args.ip_scale_l1,
        physics_dr=args.physics_dr,
        start_ms=args.start_ms,
        curriculum=args.curriculum,
        horizon=args.horizon,
        residual=args.residual,
        pid_gains=args.pid_gains,
        residual_scale=args.residual_scale,
        teacher_path=args.teacher_path or None,
        init_from_bc=args.init_from_bc or None,
        pf34=args.pf34,
        init_cs_v=args.init_cs_v,
        ip_rate_max=args.ip_rate_max,
        train_shots=args.train_shots,
        val_shot=args.val_shot,
        fold=args.fold,
        num_iters=args.num_iters,
        hidden=args.hidden,
        lr=args.lr,
        action_bias=args.action_bias,
        cutoff_ms=args.cutoff_ms,
    )
    os.environ["DINA_RUN_DIR"] = str(cfg.run_dir)
    os.environ["DINA_CURRICULUM_FILE"] = str(cfg.simulator.curriculum_file)
    schedule_file = getattr(cfg.simulator, "schedule_file", "")
    if schedule_file:
        os.environ["DINA_SCHEDULE_FILE"] = str(schedule_file)
    run_dir_file = os.environ.get("DINA_RUN_DIR_FILE", "").strip()
    if run_dir_file:
        # The eval node's checkpoint watcher reads the run directory from here.
        Path(run_dir_file).parent.mkdir(parents=True, exist_ok=True)
        Path(run_dir_file).write_text(str(cfg.run_dir), encoding="utf-8")
    done = {"status": "ok"}
    try:
        return run_training(cfg)
    except BaseException as exc:
        done = {"status": "error", "error": repr(exc), "traceback": traceback.format_exc()}
        raise
    finally:
        try:
            (Path(cfg.run_dir) / "TRAIN_DONE").write_text(
                json.dumps(done, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as exc:
            print(f"TRAIN_DONE write failed: {exc}", flush=True)


if __name__ == "__main__":
    main()
