# -*- coding: utf-8 -*-
"""FGE/HFM predictor 与 socket/docker 配置。"""

import os
import time

import ml_collections


def docker_start(cpus_per_container, reserve_percentage, base_port, sleep_time=70):
    """启动 HFM 训练/评估容器，返回容器数与评估端口。"""
    total_cores = os.cpu_count()
    if total_cores is None:
        print("警告: 无法自动检测CPU核心数，将使用默认值32。")
        total_cores = 32
    reserved_cores = max(int(total_cores * reserve_percentage / 100), 1)
    available_cores = total_cores - reserved_cores
    num_containers = available_cores // cpus_per_container
    # num_containers = 3

    if num_containers < 2:
        raise RuntimeError(
            f"计算出的容器数量 ({num_containers}) 不足以同时支持训练和评估。"
            f"至少需要2个容器 (1个用于评估，至少1个用于训练)。"
            f"请检查总核心数 ({total_cores}) 或减少每个容器的CPU分配 ({cpus_per_container})。"
        )

    num_workers = num_containers - 1
    evaluation_port = base_port + num_workers

    hfm_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "envs", "HFMmodel")
    )
    if not os.path.isdir(hfm_dir):
        raise FileNotFoundError(
            f"HFM 环境目录不存在: {hfm_dir}。"
            f"请确认 projects/exl_50u/envs/HFMmodel 路径是否正确。"
        )

    print("=" * 60)
    print("自动化并行配置")
    print(f"  - 总CPU核心数: {total_cores}")
    print(f"  - 可用CPU核心数 (减去保留核心): {available_cores}")
    print(f"  - 每个容器的CPU核心数: {cpus_per_container}")
    print(f"  - 计算出的总容器数: {num_containers}")
    print(f"  - Ray 并行工作数 (num_workers): {num_workers}")
    print(f"  - 评估专用端口: {evaluation_port}")
    print("=" * 60)

    print(f"在目录 '{hfm_dir}' 下执行关闭容器脚本...")
    os.system(f"cd {hfm_dir} && python close_container.py")
    print("所有上次启动的容器已关闭。")
    time.sleep(sleep_time)

    print(f"在目录 '{hfm_dir}' 下生成并启动新容器...")
    os.system(
        f"cd {hfm_dir} && python start_container.py "
        f"-c {cpus_per_container} -p {base_port} -n {num_containers} -y"
    )
    time.sleep(sleep_time + 90)
    print("容器已启动，可以开始训练!!!")
    return num_containers, evaluation_port


def build_socket_config(config: ml_collections.ConfigDict) -> None:
    """FGE/HFM socket/docker 配置。"""
    socket_config = config.simulator.socket_config = ml_collections.ConfigDict()
    socket_config.enabled = True
    socket_config.base_port = config.docker_port
    socket_config.port_key = "port"
    socket_config.lock_dir = None
    socket_config.cpus_per_container = 4
    socket_config.reserve_percentage = 10

    if config.docker_mode:
        num_containers, evaluation_port = docker_start(
            socket_config.cpus_per_container,
            socket_config.reserve_percentage,
            socket_config.base_port,
            sleep_time=20,
        )
    else:
        num_containers = 1
        evaluation_port = config.docker_port
    socket_config.num_containers = num_containers
    # 最后一个容器留给外部非线性评测；RLlib 内置 eval 关闭
    socket_config.monitor_eval_port = evaluation_port
    socket_config.evaluation_port = evaluation_port - 1


def build_predictor_config(config: ml_collections.ConfigDict) -> None:
    """FGE/HFM predictor 配置。"""
    build_socket_config(config)

    predictor = config.predictor = ml_collections.ConfigDict()
    predictor.time_step = config.dt
    predictor.port = config.simulator.socket_config.monitor_eval_port
    predictor.engine_name = "FGE"
    predictor.state_dim = config.raw_observation_dim
    predictor.action_dim = config.action_dim
    predictor.observation_dim = config.raw_observation_dim
    predictor.use_psm = True
    predictor.psm_config_path = config.psm_config_path

    # 与 codeup hfm_control 相同：不发 bp / q0（沿用 LX 平衡），发 Lp_scale
    fge = config.fge_config
    fge_init_config = predictor.fge_init_config = ml_collections.ConfigDict()
    fge_init_config.L_addr = fge["L_addr"]
    fge_init_config.LX_addr = fge["LX_addr"]
    fge_init_config.signeo = float(fge["signeo"])
    fge_init_config.output_shape = True
    fge_init_config.debug_mode = False
    fge_init_config.use_pid_z = True
    fge_init_config.z_target = -0.015
    fge_init_config.use_linear = True
    fge_init_config.Lp_scale = float(fge["Lp_scale"])
