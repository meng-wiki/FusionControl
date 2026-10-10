"""Multi-node plant layout (plan section 7).

Every node starts its own plants bound to 0.0.0.0 and registers them as
``host:port`` lines in a shared directory. The trainer reads the registry
(``DINA_PLANT_ENDPOINTS=@<dir or file>``) and maps worker i to endpoint
``(i - 1) % n``, so Ray env runners may live on any node. Ray itself joins the
cluster through ``RAY_ADDRESS``; ``ray.init()`` in the trainer picks it up.

Usage on each plant node (inside the runtime image)::

    python -m projects.exl_50u.dina_control.multinode plants \\
        --count 52 --base-port 5560 --registry /fs2/run/plants/train

The eval node registers into a separate directory that only the checkpoint
watcher reads (``DINA_EVAL_ENDPOINTS``).
"""
from __future__ import annotations

import argparse
import math
import os
import socket
import time
from pathlib import Path

Endpoint = tuple[str, int]


def _parse_item(item: str) -> list[Endpoint]:
    text = item.strip()
    if not text:
        return []
    host, _, ports = text.rpartition(":")
    if not host:
        host = "127.0.0.1"
    if "-" in ports:
        lo, hi = (int(v) for v in ports.split("-", 1))
        return [(host, port) for port in range(lo, hi + 1)]
    return [(host, int(ports))]


def _read_registry(path: Path) -> list[str]:
    files = sorted(path.glob("*.txt")) if path.is_dir() else [path]
    lines: list[str] = []
    for item in files:
        for line in item.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                lines.append(line)
    return lines


def parse_endpoints(text: str | None) -> list[Endpoint]:
    """``host:port``, ``host:lo-hi`` or ``@path`` items, comma separated.

    ``@path`` is a file with one item per line or a directory of ``*.txt`` files.
    """
    if not text:
        return []
    out: list[Endpoint] = []
    for chunk in str(text).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if chunk.startswith("@"):
            for line in _read_registry(Path(chunk[1:]).expanduser()):
                out.extend(_parse_item(line))
        else:
            out.extend(_parse_item(chunk))
    return out


def endpoints_from_env(name: str = "DINA_PLANT_ENDPOINTS") -> list[Endpoint]:
    return parse_endpoints(os.environ.get(name, "").strip())


def fragment_for(batch: int, num_runners: int, num_envs: int = 1) -> int:
    """Rollout fragment that keeps the batch fixed as the runner count grows."""
    return max(int(math.ceil(int(batch) / max(int(num_runners) * int(num_envs), 1))), 1)


def node_host() -> str:
    raw = os.environ.get("DINA_NODE_HOST", "").strip()
    return raw or socket.gethostname()


def write_registry(registry: Path, host: str, ports: list[int]) -> Path:
    registry.mkdir(parents=True, exist_ok=True)
    path = registry / f"{host}.txt"
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(f"{host}:{port}\n" for port in ports), encoding="utf-8")
    tmp.replace(path)
    return path


def wait_registry(registry: Path, nodes: int, timeout_s: float = 900.0) -> list[Endpoint]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        files = sorted(registry.glob("*.txt")) if registry.is_dir() else []
        if len(files) >= nodes:
            return parse_endpoints(f"@{registry}")
        time.sleep(2.0)
    raise TimeoutError(f"{registry} 中只有 {len(list(registry.glob('*.txt')))} 个节点登记")


def _cmd_plants(args) -> int:
    from .default_ray import launch_plants
    ports = launch_plants(int(args.base_port), int(args.count), bind_host=args.bind,
                          stop_existing=not args.keep_existing)
    host = args.host or node_host()
    path = write_registry(Path(args.registry), host, ports)
    print(f"{host}: {len(ports)} 个 plant 已登记到 {path}")
    if args.hold:
        while True:
            time.sleep(3600)
    return 0


def _cmd_wait(args) -> int:
    endpoints = wait_registry(Path(args.registry), int(args.nodes), float(args.timeout))
    print(f"{len(endpoints)} 个 endpoint 已就绪")
    return 0


def _cmd_show(args) -> int:
    endpoints = parse_endpoints(args.spec)
    for host, port in endpoints:
        print(f"{host}:{port}")
    if args.batch:
        print(f"# runners={len(endpoints)} fragment={fragment_for(args.batch, len(endpoints))}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="DINA 多节点 plant 登记")
    sub = parser.add_subparsers(dest="cmd", required=True)
    plants = sub.add_parser("plants", help="在本节点启动 plant 并登记")
    plants.add_argument("--count", type=int, required=True)
    plants.add_argument("--base-port", type=int, default=5560)
    plants.add_argument("--bind", default="0.0.0.0")
    plants.add_argument("--host", default="", help="登记用的主机名，默认本机 hostname")
    plants.add_argument("--registry", required=True)
    plants.add_argument("--hold", action="store_true", help="登记后常驻，作业结束时一起退出")
    plants.add_argument("--keep-existing", action="store_true",
                        help="不结束本节点已有的 plant（同一节点再起第二组，如共用节点的评估 plant）；"
                             "本组端口上的残留仍会清掉")
    plants.set_defaults(func=_cmd_plants)
    wait = sub.add_parser("wait", help="等到指定数量的节点登记完")
    wait.add_argument("--registry", required=True)
    wait.add_argument("--nodes", type=int, required=True)
    wait.add_argument("--timeout", type=float, default=900.0)
    wait.set_defaults(func=_cmd_wait)
    show = sub.add_parser("show", help="展开 endpoint 列表")
    show.add_argument("spec")
    show.add_argument("--batch", type=int, default=0)
    show.set_defaults(func=_cmd_show)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
