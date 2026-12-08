#!/usr/bin/env python3
"""Start/stop self-contained dina-plant containers (no host DINA-IMAS mount).

Examples:
  python3 scripts/start_plants.py build
  python3 scripts/start_plants.py start -n 4 -p 5560
  python3 scripts/start_plants.py status
  python3 scripts/start_plants.py stop
  python3 scripts/start_plants.py push
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
DOCKER_DIR = PKG / "docker"
CONTEXT = DOCKER_DIR / "context"
IMAGE = os.environ.get("DINA_PLANT_IMAGE", "dina-plant:latest")
REGISTRY = os.environ.get(
    "DINA_PLANT_REGISTRY",
    "crpi-1xpztxg2v2hhh8ly.cn-beijing.personal.cr.aliyuncs.com/mengwq",
)
REMOTE_NAME = os.environ.get("DINA_PLANT_REMOTE", "dina_plant")
NAME_PREFIX = os.environ.get("DINA_PLANT_PREFIX", "dina_plant_")


def _docker(args: list[str], check: bool = True, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], check=check, **kwargs)


def _image_exists(name: str) -> bool:
    r = _docker(["image", "inspect", name], check=False,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return r.returncode == 0


def _names(prefix: str) -> list[str]:
    out = subprocess.check_output(
        ["docker", "ps", "-a", "--format", "{{.Names}}"], text=True)
    return [n for n in out.splitlines() if n.startswith(prefix)]


def build(force_stage: bool = True, allow_partial: bool = False) -> int:
    sys.path.insert(0, str(PKG / "scripts"))
    from stage_plant_context import stage  # noqa: WPS433

    try:
        stage(force=force_stage, allow_partial=allow_partial)
    except FileNotFoundError as exc:
        print(f"[plant] ERROR: {exc}", file=sys.stderr)
        return 1
    if not (CONTEXT / "core" / "libdina.so").is_file():
        print("[plant] ERROR: staged context missing libdina.so", file=sys.stderr)
        return 1
    print(f"[plant] docker build → {IMAGE}")
    _docker([
        "build",
        "-f", str(DOCKER_DIR / "Dockerfile"),
        "-t", IMAGE,
        str(CONTEXT),
    ])
    _docker(["images", IMAGE, "--format",
             "{{.Repository}}:{{.Tag}}  {{.ID}}  {{.Size}}"], check=False)
    return 0


def stop_all(prefix: str = NAME_PREFIX) -> int:
    names = _names(prefix)
    if not names:
        print(f"[plant] no {prefix}* containers")
        return 0
    print(f"[plant] removing {len(names)} containers ...")
    _docker(["rm", "-f", *names], check=False)
    return 0


def status(prefix: str = NAME_PREFIX) -> int:
    _docker([
        "ps", "--filter", f"name={prefix}",
        "--format", "table {{.Names}}\t{{.Status}}\t{{.Image}}\t{{.Ports}}",
    ], check=False)
    return 0


def start(
    num: int,
    base_port: int,
    cpus: float,
    memory: str = "4G",
    prefix: str = NAME_PREFIX,
    network: str = "host",
    replace: bool = True,
) -> int:
    if not _image_exists(IMAGE):
        print(f"[plant] ERROR: image not found: {IMAGE}", file=sys.stderr)
        print("  python3 scripts/start_plants.py build", file=sys.stderr)
        print("  # or: docker pull "
              f"{REGISTRY}/{REMOTE_NAME}:latest && docker tag "
              f"{REGISTRY}/{REMOTE_NAME}:latest {IMAGE}", file=sys.stderr)
        return 1
    if replace:
        stop_all(prefix)
    elif _names(prefix):
        print(f"[plant] ERROR: {prefix}* already running; pass --replace "
              "or stop first", file=sys.stderr)
        return 1

    for i in range(1, num + 1):
        port = base_port + i - 1
        name = f"{prefix}{i}"
        cmd = [
            "docker", "run", "-d",
            "--name", name,
            "--cpus", str(cpus),
            "--memory", memory,
            "-e", f"DINA_PORT={port if network == 'host' else 5558}",
            "-e", "OMP_NUM_THREADS=1",
        ]
        if network == "host":
            cmd.extend(["--network", "host"])
        else:
            cmd.extend(["-p", f"{port}:5558"])
        cmd.append(IMAGE)
        subprocess.check_call(cmd)
        print(f"[plant] started {name} :{port} (no host mounts)")

    time.sleep(1.5)
    ok = 0
    for i in range(num):
        port = base_port + i
        r = subprocess.call(
            ["bash", "-c", f"ss -ltn | grep -q ':{port} '"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r == 0:
            ok += 1
    print(f"[plant] listening {ok}/{num} ports "
          f"{base_port}–{base_port + num - 1}")
    if ok < num:
        print("[plant] WARNING: some ports not listening; docker logs "
              f"{prefix}1", file=sys.stderr)
        return 2
    return 0


def push(tag: str = "latest") -> int:
    remote = f"{REGISTRY}/{REMOTE_NAME}:{tag}"
    if not _image_exists(IMAGE):
        print(f"[plant] ERROR: local image missing: {IMAGE}", file=sys.stderr)
        return 1
    print(f"[plant] tag {IMAGE} → {remote}")
    _docker(["tag", IMAGE, remote])
    print(f"[plant] push {remote}")
    r = _docker(["push", remote], check=False)
    if r.returncode != 0:
        print("[plant] push failed (check docker login to Aliyun CR)",
              file=sys.stderr)
        return r.returncode
    print(f"[plant] pushed {remote}")
    return 0


def mounts_of(name: str) -> str:
    out = subprocess.check_output(
        ["docker", "inspect", "-f", "{{json .Mounts}}", name], text=True)
    return out.strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_start = sub.add_parser("start", help="Start N self-contained plants")
    p_start.add_argument("-n", "--num", type=int, required=True)
    p_start.add_argument("-p", "--port", type=int, default=5560)
    p_start.add_argument("-c", "--cpus", type=float, default=1.0)
    p_start.add_argument("-m", "--memory", default="4G")
    p_start.add_argument("--prefix", default=NAME_PREFIX)
    p_start.add_argument(
        "--network", choices=["host", "bridge"], default="host",
        help="host: DINA_PORT=base+i (Linux). bridge: -p port:5558")
    p_start.add_argument(
        "--replace", action="store_true", default=True,
        help="Remove existing prefix* first (default)")
    p_start.add_argument(
        "--no-replace", action="store_true",
        help="Fail if prefix* already exist")
    p_start.add_argument("--no-cpuset", action="store_true",
                         help=argparse.SUPPRESS)

    p_stop = sub.add_parser("stop", help="Remove prefix* containers")
    p_stop.add_argument("--prefix", default=NAME_PREFIX)
    p_stat = sub.add_parser("status", help="List prefix* containers")
    p_stat.add_argument("--prefix", default=NAME_PREFIX)
    p_build = sub.add_parser("build", help="Stage assets and docker build")
    p_build.add_argument(
        "--allow-partial", action="store_true",
        help="Allow image build when some 700 ms checkpoints are missing")
    p_push = sub.add_parser("push", help="Tag + push to Aliyun CR")
    p_push.add_argument("--tag", default="latest")

    args = ap.parse_args()
    if args.cmd == "build":
        return build(allow_partial=bool(getattr(args, "allow_partial", False)))
    if args.cmd == "stop":
        return stop_all(args.prefix)
    if args.cmd == "status":
        return status(args.prefix)
    if args.cmd == "push":
        return push(tag=args.tag)
    replace = not bool(getattr(args, "no_replace", False))
    return start(
        num=args.num,
        base_port=args.port,
        cpus=args.cpus,
        memory=args.memory,
        prefix=args.prefix,
        network=args.network,
        replace=replace,
    )


if __name__ == "__main__":
    raise SystemExit(main())
