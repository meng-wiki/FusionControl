"""Build the plant client used by training, evaluation, and tests."""
from __future__ import annotations

import os
from typing import Any


def _section(config: Any, name: str, default=None):
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def _as_dict(value) -> dict:
    if value is None:
        return {}
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return dict(value)
    return dict(value)


def make_engine(config, port: int | None, shot: int, host: str | None = None):
    """native/docker/off talk to plant_server. surrogate stays in-process."""
    mode = os.environ.get("DINA_PLANT_MODE", "native").strip().lower()
    if mode == "surrogate":
        trainer = _as_dict(_section(config, "trainer", {}))
        debugging = trainer.get("debugging") or {}
        seed = int(debugging.get("seed", os.environ.get("DINA_SEED", "0") or 0))
        from .surrogate_plant import SurrogatePlant
        return SurrogatePlant(config={"seed": seed, "shot": int(shot)})
    from projects.exl_50u.envs.DINAmodel.dina_predictor import DinaWarmStartPredictor

    predictor = _as_dict(_section(config, "predictor", {}))
    if port is not None:
        predictor["port"] = int(port)
    predictor["shot"] = int(shot)
    if host:
        predictor["host"] = str(host)
    predictor.setdefault("host", "127.0.0.1")
    predictor.setdefault("action_dim", 11)
    predictor.setdefault("timeout", 600.0)
    predictor.setdefault("auto_connect", False)
    return DinaWarmStartPredictor(config=predictor)
