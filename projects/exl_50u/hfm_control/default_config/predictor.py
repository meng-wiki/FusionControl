# -*- coding: utf-8 -*-
"""FGE/HFM predictor config (hfm_control/default_config/predictor.py, docker_mode=False branch only).

The container is not started or stopped here; it must already listen on 127.0.0.1:docker_port.
"""
import ml_collections


def build_socket_config(config: ml_collections.ConfigDict) -> None:
    socket_config = config.simulator.socket_config = ml_collections.ConfigDict()
    socket_config.enabled = True
    socket_config.base_port = config.docker_port
    socket_config.port_key = "port"
    socket_config.num_containers = 1
    socket_config.monitor_eval_port = config.docker_port
    socket_config.evaluation_port = config.docker_port - 1


def build_predictor_config(config: ml_collections.ConfigDict) -> None:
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
    fge = config.fge_config
    fge_init_config = predictor.fge_init_config = ml_collections.ConfigDict()
    fge_init_config.L_addr = fge["L_addr"]
    fge_init_config.LX_addr = fge["LX_addr"]
    fge_init_config.signeo = float(fge["signeo"])
    fge_init_config.output_shape = True
    fge_init_config.debug_mode = False
    fge_init_config.use_pid_z = True
    fge_init_config.z_target = float(fge.get("Z", -0.015))
    fge_init_config.use_linear = True
    if fge.get("Lp_scale") not in (None, ""):
        fge_init_config.Lp_scale = float(fge["Lp_scale"])
