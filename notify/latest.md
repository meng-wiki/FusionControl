运行时镜像在天河上验证通过。

- SIF：/fs2/home/mengweiqi/work/images/dina_runtime_20261010.sif（备份 docker-archive 同目录）
- 容器内编译的 libdina 与 nkuai 版本开环 Ip 完全一致
- debug6 单节点：开环、PPO 1 轮、S1 冒烟 31 项通过
- debug6 2 节点：Ray 跨节点采样通过
- 注意：天河单 plant 每步约 1.7 s（714 ms 后约 3 s），比 nkuai 慢，算力估计需重算
- PR：https://github.com/meng-wiki/FusionControl/pull/6
