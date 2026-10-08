"""Train a DINA policy. This wraps the existing Ray runner and records run_meta.json."""
from __future__ import annotations

import argparse
import os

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
    parser.add_argument("--obs-version", default="v2")
    parser.add_argument("--obs-blocks", default="err,dref,ref_shape,ipf,prev_action")
    parser.add_argument("--target-mode", default="mixed")
    parser.add_argument("--ip-scale-l1", default="0.70,1.10")
    parser.add_argument("--physics-dr", default="client,vs_pid")
    parser.add_argument("--start-ms", default="660,680,700,720,740")
    parser.add_argument("--curriculum", default=None, choices=["perf", "linear", "off", "fixed"])
    parser.add_argument("--horizon", default="200,500")
    parser.add_argument("--residual", default="none", choices=["none", "pid"])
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


def main(argv=None):
    args = _build_parser().parse_args(argv)
    if args.require_clean:
        from .profiles import git_revision
        revision = git_revision()
        if revision.get("dirty"):
            raise SystemExit("工作区相对 HEAD 有改动，--require-clean 拒绝开训")
    start_plants = not args.no_plants and args.profile != "smoke-surrogate"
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
        init_cs_v=args.init_cs_v,
        ip_rate_max=args.ip_rate_max,
        train_shots=args.train_shots,
        val_shot=args.val_shot,
        fold=args.fold,
        num_iters=args.num_iters,
        hidden=args.hidden,
        lr=args.lr,
    )
    os.environ["DINA_RUN_DIR"] = str(cfg.run_dir)
    os.environ["DINA_CURRICULUM_FILE"] = str(cfg.simulator.curriculum_file)
    return run_training(cfg)


if __name__ == "__main__":
    main()
