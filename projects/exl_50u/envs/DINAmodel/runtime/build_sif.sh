#!/bin/bash
# 在天河登录节点构建运行时 SIF。
#   bash build_sif.sh [输出.sif]           # 默认 /fs2/home/$USER/work/images/dina_runtime_<日期>.sif
#   METHOD=def bash build_sif.sh           # 跳过 podman，直接 apptainer build --fakeroot
#   METHOD=pull TAG=<标签> bash build_sif.sh  # 从镜像仓库拉取（REGISTRY_IMAGE 可改）
#
# podman 路线：/etc/subuid 里没有本用户，rootless podman 只有单 uid 映射，
# 默认 overlay 存储解包镜像时 lchown 失败；改用 vfs + ignore_chown_errors，存储放本地盘 /tmp。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATE="$(date +%Y%m%d)"
OUT="${1:-/fs2/home/${USER}/work/images/dina_runtime_${DATE}.sif}"
METHOD="${METHOD:-podman}"
TAG="${TAG:-${DATE}}"
IMAGE="localhost/dina_runtime:${TAG}"
REGISTRY_IMAGE="${REGISTRY_IMAGE:-crpi-1xpztxg2v2hhh8ly.cn-beijing.personal.cr.aliyuncs.com/mengwq/dina_plant}"
PODMAN_STORE="${PODMAN_STORE:-/tmp/${USER}-podman}"
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-/tmp/${USER}-apptainer-tmp}"
export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-/tmp/${USER}-apptainer-cache}"
mkdir -p "$(dirname "$OUT")" "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"

if command -v module >/dev/null 2>&1; then
    module add proxy/proxy apptainer/1.3.6 || true
fi

podman_() {
    podman --root "${PODMAN_STORE}/root" --runroot "${PODMAN_STORE}/run" \
        --storage-driver vfs --storage-opt vfs.ignore_chown_errors=true "$@"
}

case "$METHOD" in
podman)
    mkdir -p "${PODMAN_STORE}/root" "${PODMAN_STORE}/run"
    podman_ build --format docker -t "$IMAGE" "$HERE"
    TAR="${APPTAINER_TMPDIR}/dina_runtime_${TAG}.tar"
    rm -f "$TAR"
    podman_ save --format docker-archive -o "$TAR" "$IMAGE"
    apptainer build --force "$OUT" "docker-archive://${TAR}"
    rm -f "$TAR"
    ;;
def)
    cd "$HERE"
    apptainer build --force --fakeroot "$OUT" dina_runtime.def
    ;;
pull)
    apptainer pull --force "$OUT" "docker://${REGISTRY_IMAGE}:${TAG}"
    ;;
*)
    echo "未知 METHOD=$METHOD（podman|def|pull）" >&2
    exit 2
    ;;
esac

apptainer exec "$OUT" cat /opt/dina_runtime/VERSION
echo "SIF: $OUT"
