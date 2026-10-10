# DINA 运行时镜像（天河 / nkuai 通用）

只含运行环境，不含 DINA、fusioncontrol 代码和检查点；运行时把代码目录挂进容器。

| 项 | 内容 |
|---|---|
| 基础镜像 | Ubuntu 26.04（glibc 2.43） |
| 编译器 | gcc / gfortran 15.2.0（`15.2.0-16ubuntu1`，与 nkuai 编 `libdina.so` 的版本相同） |
| Python | 3.12（uv 安装的 python-build-standalone），venv 在 `/opt/venv`，已加入 `PATH` |
| 依赖 | `torch==2.9.1+cpu`、`ray[rllib]==2.52.0` 及 `requirements-runtime.txt`；完整版本见镜像内 `/opt/dina_runtime/pip-freeze.txt` |
| 默认环境 | `OMP_NUM_THREADS=1`、`DINA_PLANT_WORK_DIR=/tmp/dina_plant_work`、`RAY_USAGE_STATS_ENABLED=0` |

`Dockerfile` 和 `dina_runtime.def` 内容等价，改依赖时两边一起改。

## 有 docker 的机器上构建

```bash
cd fusioncontrol/projects/exl_50u/envs/DINAmodel/runtime
docker build -t dina_runtime:20261010 .      # 拉不到 daocloud 时加 --build-arg BASE_IMAGE=ubuntu:26.04
```

## 天河构建 SIF

登录节点（rootless podman 没有 subuid，脚本用 vfs + `ignore_chown_errors`，存储放本地盘 `/tmp`）：

```bash
bash build_sif.sh                                   # podman build → docker-archive → SIF
METHOD=def bash build_sif.sh                        # apptainer build --fakeroot（podman 不可用时）
METHOD=pull TAG=<标签> bash build_sif.sh            # 从镜像仓库拉取（REGISTRY_IMAGE 可改）
```

天河实测（2026-10-10）：podman 构建约 9 分钟，转 SIF 约 2 分钟，`.def` 走 `--fakeroot` 约 5 分钟，
两条路线 `pip-freeze` 相同（`pip-freeze-20261010.txt`）。

**天河运行 SIF 前要装 squashfuse。** 模块版 apptainer 1.3.6 不带 squashfuse，`/fs2` 又是 nosuid，
默认每次 `apptainer exec` 都会把整个 SIF 解包成临时沙箱（解到模块设定的 `~/.tmp`，Lustre 上要几分钟）。
把 EPEL8 的 `squashfuse-0.1.104` 和 `squashfuse-libs` 两个 rpm 用 `rpm2cpio | cpio -idm` 解到用户目录，
再写一个设好 `LD_LIBRARY_PATH` 的 `squashfuse_ll` 包装脚本放进 `PATH`，`exec` 启动即降到约 0.5 s。
同时把 `APPTAINER_TMPDIR` 设到 `/tmp`。注意：`exec` 的主进程一退出，apptainer 会终止 squashfuse，
同一次 `exec` 里放到后台的进程（比如 plant_server）随即看不到镜像文件；plant 要和使用它的进程在同一次 `exec` 里。

## 使用

```bash
module add apptainer/1.3.6
SIF=/fs2/home/$USER/work/images/dina_runtime_20261010.sif
# 用镜像内 gfortran 15 编译 libdina.so（在 DINA 副本目录里编，避免改动已入库的 libdina.so）
apptainer exec -B /fs2 $SIF bash -c 'cd <DINA副本> && FC=gfortran make -C src/scenario dina_99.a && \
    FC=gfortran CFLAGS="-fPIC -w -std=gnu17" make -C src/controllers/kmc kmc.a && bash python/core/build_libdina.sh'
# 训练（native plant 模式原样可用）
apptainer exec --cleanenv -B /fs2 --pwd <fusioncontrol> --env PYTHONPATH=<fusioncontrol> \
    --env DINA_ROOT=<DINA> $SIF python -m projects.exl_50u.dina_control.train --profile medium ...
```

容器内文件系统只读：plant 工作目录、Ray 临时目录都在宿主 `/tmp`（Apptainer 默认绑定），对象存储用宿主 `/dev/shm`。
