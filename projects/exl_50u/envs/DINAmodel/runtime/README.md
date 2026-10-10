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

## nkuai（docker）构建并推送到阿里云

```bash
cd fusioncontrol/projects/exl_50u/envs/DINAmodel/runtime
VER=20261010
REG=crpi-1xpztxg2v2hhh8ly.cn-beijing.personal.cr.aliyuncs.com/mengwq/dina_plant
docker build -t dina_runtime:$VER .          # 拉不到 daocloud 时加 --build-arg BASE_IMAGE=ubuntu:26.04
docker tag dina_runtime:$VER $REG:runtime-$VER
docker login --username=dt_4881761924 crpi-1xpztxg2v2hhh8ly.cn-beijing.personal.cr.aliyuncs.com
docker push $REG:runtime-$VER
```

## 天河构建 SIF

登录节点（rootless podman 没有 subuid，脚本用 vfs + `ignore_chown_errors`，存储放本地盘 `/tmp`）：

```bash
bash build_sif.sh                                   # podman build → docker-archive → SIF
METHOD=def bash build_sif.sh                        # apptainer build --fakeroot（podman 不可用时）
METHOD=pull TAG=runtime-20261010 bash build_sif.sh  # 从阿里云公开仓库拉 nkuai 推送的镜像
```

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
