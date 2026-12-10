"""Run S seed 1 (it 1080) closed loop on FGE through hfm_control, unchanged.

    python run_s1_fge.py --port 2231 --psm inverse --steps 200 --tag inv
    python run_s1_fge.py --stub ...   # pipeline smoke test without FGE

hfm_control's get_config() is used as-is. Only its docker_start() is
replaced, because the original closes every hfm container on the host and
starts new ones; here one container is started by hand on --port.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODEUP = Path(os.environ.get("CODEUP_ROOT", "/home/nkuai/data/workarea/codeup-sgy"))
HFM_DIR = CODEUP / "projects/exl_50u/hfm_control"
sys.path.insert(0, str(CODEUP))
sys.path.insert(0, str(HFM_DIR / "default_config"))
sys.path.insert(0, str(HERE))
try:
    import tkinter  # noqa: F401
except ImportError:
    sys.path.append(str(HERE / "shims"))


KA500_ANCHORS_MS = np.array([500.0, 600.0, 700.0, 750.0, 800.0, 1100.0, 1200.0])
KA500_VALUES = np.array([
    [0.0, 0.0, 0.0, 0.0],
    [260.0, 0.27, 1.03, 1.5],
    [400.0, 0.27, 1.16, 1.5],
    [450.0, 0.31, 1.205, 1.9],
    [500.0, 0.31, 1.25, 1.9],
    [500.0, 0.31, 1.25, 1.9],
    [500.0, 0.31, 1.25, 1.9],
])


W20440_150 = np.array([336.05e3, 0.270, 1.115, 1.574])
W20440_400 = np.array([500e3, 0.332, 1.278, 1.927])


def ka500_target_A(t_dina_ms: float) -> np.ndarray:
    """S training 500 kA table (references.KA500_*), Ip in A."""
    out = np.array([np.interp(t_dina_ms, KA500_ANCHORS_MS, KA500_VALUES[:, i]) for i in range(4)])
    out[0] *= 1e3
    return out


def target_array(spec: str, steps: int, t0_dina_ms: float):
    """None keeps hfm_control's constant target."""
    if spec == "hfm":
        return None
    if spec == "ka500":
        return np.stack([ka500_target_A(t0_dina_ms + k) for k in range(steps + 5)])
    if spec == "w20440":
        # 20440 waypoints from the two FGE 20440 equilibria: ini_20440_150_v4.1 state at 150 ms
        # (FGE step-0 output) and hfm_control/assets/20440.yml at 400 ms; linear between, flat after.
        t = 150.0 + np.arange(steps + 5)
        w = (np.clip((t - 150.0) / 250.0, 0.0, 1.0))[:, None]
        return W20440_150 + w * (W20440_400 - W20440_150)
    if spec.startswith("const:"):
        v = np.array([float(x) for x in spec[6:].split(",")])
        return np.tile(v, (steps + 5, 1))
    raise ValueError(spec)


# Per-channel std on [Ip A, Rmin m, Rmax m, kappa].
OBS_NOISE_STD = {
    "zero": [0.0, 0.0, 0.0, 0.0],
    "hfm": [6000.0, 0.01, 0.03, 0.03],  # hfm_control/default_config/system.py::fge_observation_preprocess_operators
    "s": [6000.0, 0.005, 0.03, 0.03],   # cep-s dina_simulator.default_noise_ops (_IP_NOISE_A = 6000)
}


def load_hfm_config(port: int, run_mode: str, fge_yml: str | None = None,
                    obs_noise: str | None = None, obs_delay: int | None = None):
    import predictor as hfm_predictor_cfg  # hfm_control/default_config/predictor.py

    if obs_noise is not None or obs_delay is not None:
        import system as hfm_system
        hfm_ops = hfm_system.fge_observation_preprocess_operators()
        std = OBS_NOISE_STD[obs_noise] if obs_noise is not None else [op["params"]["std"] for op in hfm_ops[:4]]
        delay = int(obs_delay) if obs_delay is not None else int(hfm_ops[4]["params"]["delay_steps"])

        def custom_ops():
            ops = [{"name": "gaussian_noise", "params": {"mean": 0.0, "std": float(s), "channels": [k]}}
                   for k, s in enumerate(std) if s > 0]
            ops.append({"name": "delay", "params": {"delay_steps": delay, "channels": [0, 1, 2, 3]}})
            return ops

        hfm_system.fge_observation_preprocess_operators = custom_ops

    hfm_predictor_cfg.docker_start = lambda *a, **k: (2, port)
    import default as hfm_default  # hfm_control/default_config/default.py

    if fge_yml:
        import yaml as _yaml
        override = _yaml.safe_load(Path(fge_yml).read_text(encoding="utf-8"))

        class _YamlShim:
            FullLoader = _yaml.FullLoader

            @staticmethod
            def load(stream, Loader=None):
                return dict(override)
        hfm_default.yaml = _YamlShim

    if run_mode != "train":
        # get_config() hardcodes run_mode="train"; deploy drops the noise/delay operators.
        import system as hfm_system
        orig = hfm_system.build_system_config

        def patched(config):
            config.run_mode = run_mode
            orig(config)
        hfm_default.build_system_config = patched
    return hfm_default.get_config()


def make_stub_engine(init):
    from fusion_control.predictor._base import PredictorBase

    class StubEngine(_StubMixin, PredictorBase):
        def __init__(self, init):
            self.init = dict(init)
            PredictorBase.__init__(self, "stub", "stub", {"time_step": 0.001})
            self._parse_config()

        def get_model_info(self):
            return {}

        def _parse_config(self):
            self.time_step = 0.001
            self.state_dim = self.observation_dim = 4
            self.action_dim = 12

    return StubEngine(init)


class _StubMixin:
    """Tiny first-order stand-in for FGE, for pipeline checks only."""

    def reset(self, *a, **k):
        self.s = np.array([self.init["Ip"], self.init["Rmin"], self.init["Rmax"], self.init["kappa"]])
        self.ipf = np.array([-5000.0, 3000, 3000, 500, 500, 2000, 2000, -4000, -4000, -3000, -3000, 0.0])
        return self._obs()

    def step(self, action):
        u = np.asarray(action, dtype=float)
        self.s[0] += -0.5 * (u[0] - 0.0)
        self.ipf[:11] += 0.5 * u[:11]
        return self._obs()

    def _obs(self):
        return {"Ip": self.s[0], "Rmin": self.s[1], "Rmax": self.s[2], "kappa": self.s[3],
                "I_PF": self.ipf.tolist(), "is_failure": False, "failure": False}

    def close(self):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=2231)
    ap.add_argument("--psm", choices=["inverse", "direct"], default="inverse")
    ap.add_argument("--vs", type=float, default=0.0, help="VS UOUT [V]")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--mode", choices=["train", "deploy"], default="train",
                    help="train keeps hfm_control noise+delay operators; deploy drops them")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--zero-policy", action="store_true", help="a=0: fixed start bias only (baseline)")
    ap.add_argument("--out", default=str(HERE.parent / "results"))
    ap.add_argument("--volt-offset", default="", help="6 pair volts added after the policy, e.g. 0,0,0,0,20,0")
    ap.add_argument("--bias", default="", help="6 pair bias volts replacing the 14488@700 bias")
    ap.add_argument("--fge-yml", default="", help="local yml replacing hfm_control/assets/<shot>.yml")
    ap.add_argument("--target", default="hfm", help="hfm | ka500 | w20440 | const:Ip,Rmin,Rmax,kappa")
    ap.add_argument("--policy", default="", help="policy npz (default S seed 1 it1080)")
    ap.add_argument("--integral", action="store_true", help="SI: v7 conditional integrals on")
    ap.add_argument("--t0-dina-ms", type=float, default=900.0, help="DINA time of step 0 for --target ka500")
    ap.add_argument("--obs-noise", choices=sorted(OBS_NOISE_STD), default=None,
                    help="replace the hfm 4-channel observation noise (train mode)")
    ap.add_argument("--obs-delay", type=int, default=None, help="replace the hfm observation delay steps")
    args = ap.parse_args()
    np.random.seed(args.seed)

    config = load_hfm_config(args.port, args.mode, args.fge_yml or None, args.obs_noise, args.obs_delay)
    print("observation_operators:", json.dumps([dict(o) for o in config.system.observation_operators], default=str))
    from fusion_control.system.base_system import UnitSystem
    from projects.exl_50u.envs.Environment_enn import fge_simulator
    from s1_adapter import SAdapterController

    if args.stub:
        engine = make_stub_engine(config.initial_values)
    else:
        from projects.exl_50u.envs.HFMmodel.hfm_predictor import HFMSocketPredictor
        engine = HFMSocketPredictor(config=config.predictor)
    config.simulator.engine = engine
    simulator = fge_simulator.FGESimulator(name="HFM", config=config.simulator)
    system = UnitSystem(name="EXL_50U_HFM_S1", simulator=simulator, config=config.system)

    ctrl_cfg = config.controller.to_dict()
    ctrl_cfg.update({
        "hfm_action_min": list(config.action_min),
        "hfm_action_max": list(config.action_max),
        "target_values": [config.target_values[k] for k in config.target_keys],
        "psm_mode": args.psm,
        "psm_config_path": config.predictor.psm_config_path,
        "vs_uout": args.vs,
        "zero_policy": args.zero_policy,
        "volt_offset": [float(x) for x in args.volt_offset.split(",")] if args.volt_offset else None,
        "bias_v": [float(x) for x in args.bias.split(",")] if args.bias else None,
        "policy_npz": args.policy or None,
        "integral_enabled": args.integral,
        "target_traj": target_array(args.target, args.steps, args.t0_dina_ms),
    })
    controller = SAdapterController(name="S1_it1080", config=ctrl_cfg)
    system.controller = controller

    system.sys_config.max_steps = args.steps
    system.simulator.max_steps = args.steps
    system.simulator.config["max_steps"] = args.steps
    tgt_arr = target_array(args.target, args.steps, args.t0_dina_ms)
    if tgt_arr is not None:
        keys = list(config.target_keys)
        system.simulator.config["target"] = {
            "mode": "trajectory", "keys": keys,
            "values": {k: [(i * 0.001, [float(tgt_arr[i, j])]) for i in range(len(tgt_arr))]
                       for j, k in enumerate(keys)}}
    system.simulator.target_provider = system.simulator._init_target_provider(
        system.simulator.config.get("target", None))
    tag = args.tag or f"{args.psm}_vs{args.vs:g}_{args.mode}_s{args.seed}"
    out = Path(args.out) / tag
    out.mkdir(parents=True, exist_ok=True)
    system.sys_config.save_path = str(out / "hfm_results")

    t0 = time.time()
    result = system.run_closed_loop(max_steps=args.steps, plot=False)
    wall = time.time() - t0
    hist = system.history_arrays()
    infos = list(system.history.get("info", []))
    raw = []
    for item in infos:
        o = item.get("observation") if isinstance(item, dict) else None
        if isinstance(o, dict) and "Ip" in o:
            raw.append([float(o["Ip"]), float(o["Rmin"]), float(o["Rmax"]), float(o["kappa"])]
                       + [float(v) for v in list(o.get("I_PF", [np.nan] * 12))[:12]]
                       + [float(o.get("Z", np.nan)) if not isinstance(o.get("Z"), (list, tuple)) else np.nan])
    raw = np.asarray(raw, dtype=float)
    tr = controller.trace
    np.savez(out / "trace.npz",
             raw=raw,
             actions=np.asarray(hist["actions"], dtype=float),
             obs28=np.asarray([t["obs28"] for t in tr]),
             a=np.asarray([t["a"] for t in tr]),
             volts_S=np.asarray([t["volts_S"] for t in tr]),
             uout7=np.asarray([t["uout7"] for t in tr]),
             expected_actual=np.asarray([t["expected_actual"] for t in tr]),
             target=np.asarray([t["target"] for t in tr]),
             rel_err=np.asarray([t["rel_err"] for t in tr]),
             z_kappa=np.asarray([t.get("z_kappa", 0.0) for t in tr]),
             int_gate=np.asarray([t.get("int_gate", np.zeros(4)) for t in tr]))
    n_steps = len(tr)
    summary = {"tag": tag, "steps_done": n_steps, "steps_req": args.steps, "wall_s": round(wall, 1),
               "psm": args.psm, "vs_uout": args.vs, "mode": args.mode, "obs_noise": args.obs_noise, "obs_delay": args.obs_delay,
               "seed": args.seed, "zero_policy": args.zero_policy,
               "volt_offset": args.volt_offset, "bias": args.bias, "fge_yml": args.fge_yml,
               "target_spec": args.target, "policy": args.policy, "integral": args.integral, "t0_dina_ms": args.t0_dina_ms,
               "policy_global_timestep": controller.net.global_timestep}
    if raw.size:
        tgt = np.asarray([config.target_values[k] for k in config.target_keys])
        if tgt_arr is not None:
            tgt = tgt_arr[:len(raw)]
        rel = (raw[:, :4] - tgt) / tgt
        summary["final"] = dict(zip(config.target_keys, raw[-1, :4].tolist()))
        for lo, hi, name in ((0, None, "all"), (max(len(rel) - 50, 0), None, "last50")):
            summary[f"mean_abs_rel_{name}"] = dict(zip(config.target_keys, np.abs(rel[lo:hi]).mean(0).round(5).tolist()))
        coil_ratio = np.abs(raw[:, 4:15]) / (np.array([30, 14, 14] + [12] * 8) * 1000.0)
        summary["max_coil_ratio"] = float(coil_ratio.max())
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False))
    try:
        engine.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
