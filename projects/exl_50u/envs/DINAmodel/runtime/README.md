# DINA 运行时镜像（天河 / nkuai 通用）

只含运行环境，不含 DINA、fusioncontrol 代码和检查点；运行时把代码目录挂进容器。

| 项 | 内容 |
|---|---|
| 基础镜像 | Ubuntu 26.04（glibc 2.43） |
| 编译器 | gcc / gfortran 15.2.0（`15.2.0-16ubuntu1`，与 nkuai 编 `libdina.so` 的版本相同） |
| Python | 3.12（uv 安装的 python-build-standalone），venv 在 `/opt/venv`，已加入 `PATH` |
| 依赖 | `torch==2.9.1+cpu`、`ray[rllib]==2.52.0` 及 `requirements-runtime.txt`；完整版本见镜像内 `/opt/dina_runtime/pip-freeze.txt` |
| 默认环境 | `OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`DINA_PLANT_WORK_DIR=/tmp/dina_plant_work`、`RAY_USAGE_STATS_ENABLED=0` |
| 绑核 | 镜像内有 `numactl`。天河是 cgroup v1，`apptainer --cpus` 不可用，绑核在镜像外做 |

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

## 线程与绑核（天河 debug6，2026-10-10）

libdina 不链接 OpenMP/BLAS。numpy 和 torch 会按线程变量开线程，所以镜像默认把 `OMP`、`MKL`、`OPENBLAS` 都设成 1。已发布的 `dina_runtime_20261010b.sif` 是在写入 `OPENBLAS_NUM_THREADS` 之前打的，天河作业脚本会再导出这三个变量。天河 rootless apptainer 不能用 `--cpus`（cgroup v1）。每个 plant 的绑核在镜像外完成：`numactl --physcpubind=<核> --membind=<该核的 NUMA 节点>`，核按两个 NUMA 交替分配，0、1 号核留给 Ray。脚本在 `/fs2/home/mengweiqi/work/tianhe/scripts/plant_bind.sh`，不进这个仓库。

debug6 上 1/28/54 个 plant、各 20 步（14795@700 ms，整步墙钟）：

| plant 数 | 不绑核 | 绑核 |
|---|---|---|
| 1（线程=1） | 1.718 s/步 | 1.717 s/步 |
| 1（不设线程变量） | 1.717 s/步，逐步时间与上两行相同 | — |
| 28（交替 NUMA） | 2.035 s/步 | 2.024 s/步 |
| 54 | 2.318 s/步 | 2.300 s/步 |

1 个 plant 时，714 ms 之后约 2.7–3.1 s/步，三种线程/绑核设置的逐步时间重合，所以这段变慢不是线程打出来的。28 个 plant 如果按顺序把核填满 node0，绑核比不绑慢约 9%（2.222 s 对 2.043 s）；改成两路交替后两者一样。54 个 plant 绑核没有收益。满负载比单 plant 慢大约 35%。
