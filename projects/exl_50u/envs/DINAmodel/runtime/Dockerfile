# DINA / fusioncontrol 运行时镜像（只含环境，不含代码与存点）
#
# 内容：Ubuntu 26.04 + GCC/gfortran 15.2.0（与 nkuai 编出 libdina.so 的工具链相同）
#      + Python 3.12 venv（/opt/venv）+ CPU 版 torch + ray[rllib]==2.52.0 等训练依赖。
# DINA、fusioncontrol 仓库和检查点在运行时挂载（天河：apptainer exec -B /fs2 ...）。
#
# 构建（nkuai，docker）：
#   docker build -t dina_runtime:<版本> projects/exl_50u/envs/DINAmodel/runtime
# 国内网络可覆盖以下 build-arg；默认值在 nkuai 和天河（经代理）上可用。
ARG BASE_IMAGE=docker.m.daocloud.io/library/ubuntu:26.04
FROM ${BASE_IMAGE}

ARG APT_MIRROR=http://mirrors.aliyun.com/ubuntu
ARG PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ARG TORCH_VERSION=2.9.1
ARG PYTHON_VERSION=3.12
# 留空则从 GitHub 下载 python-build-standalone；国内可指向镜像
ARG UV_PYTHON_INSTALL_MIRROR=

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

# rootless podman（单 uid 映射）里 apt 无法切换到 _apt 用户，统一用 root 沙箱
RUN echo 'APT::Sandbox::User "root";' > /etc/apt/apt.conf.d/99sandbox-root \
    && if [ -n "${APT_MIRROR}" ]; then \
         sed -i -E "s#https?://(archive|security|ports)\.ubuntu\.com/ubuntu/?#${APT_MIRROR}/#g" \
             /etc/apt/sources.list.d/ubuntu.sources; \
       fi \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        gcc-15 g++-15 gfortran-15 gcc g++ gfortran make binutils \
        libgfortran5 \
        python3 python3-pip \
        git ca-certificates curl procps iproute2 hostname less numactl \
    && rm -rf /var/lib/apt/lists/* \
    && gfortran --version | head -1 | grep -q ' 15\.2\.0' \
    && gcc --version | head -1 | grep -q ' 15\.2\.0'

ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:${PATH}

COPY requirements-runtime.txt /opt/dina_runtime/requirements-runtime.txt

RUN pip3 install --break-system-packages --no-cache-dir -i "${PIP_INDEX}" uv \
    && UV_PYTHON_INSTALL_MIRROR="${UV_PYTHON_INSTALL_MIRROR}" uv python install "${PYTHON_VERSION}" \
    && uv venv --python "${PYTHON_VERSION}" /opt/venv \
    && uv pip install --python /opt/venv/bin/python --index-url "${TORCH_INDEX}" \
        "torch==${TORCH_VERSION}" \
    && uv pip install --python /opt/venv/bin/python --index-url "${PIP_INDEX}" \
        -r /opt/dina_runtime/requirements-runtime.txt \
    && uv pip freeze --python /opt/venv/bin/python > /opt/dina_runtime/pip-freeze.txt \
    && python -c "import torch, ray, ray.rllib, gymnasium, numpy, yaml; \
assert not torch.cuda.is_available(); print('torch', torch.__version__, 'ray', ray.__version__)"

# 容器文件系统只读：plant 会话目录和 Ray 临时目录都要放到可写的绑定目录
ENV OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    DINA_PLANT_WORK_DIR=/tmp/dina_plant_work \
    PYTHONDONTWRITEBYTECODE=1 \
    RAY_USAGE_STATS_ENABLED=0

RUN { echo "dina_runtime"; \
      echo "gfortran: $(gfortran --version | head -1)"; \
      echo "python:   $(/opt/venv/bin/python --version)"; \
      echo "glibc:    $(ldd --version | head -1)"; } > /opt/dina_runtime/VERSION

WORKDIR /tmp
CMD ["/bin/bash"]
