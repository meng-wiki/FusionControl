# DINA 补丁

`0001-dina-plant-v3.patch` 是 DINA 仓库分支 `cursor/plant-overrides-pf34-79c1` 上的提交（基于 DINA `01e1c81`），内容如下：

- `python/exl-50U/plant_server.py`：
  - 会话工作目录改为 `DINA_PLANT_WORK_DIR/run_<pid>`，不再读取 `DINA_RUN_DIR`；
  - 新增 RESET 参数 `dina_overrides`、`pf34_connect`、`pf34_res_ohm`。
- `python/exl-50U/README_RL_plant.md`：DINA 侧的编译、检查点生成和 plant 协议说明。

本仓库 `docker/context/python/exl-50U/plant_server.py` 中的副本与补丁后的版本完全一致。

如果 DINA 一侧还没有合并这个提交，在 DINA 仓库根目录执行：

```bash
cd ../DINA            # 与 FusionControl/ 并列
git am ../FusionControl/projects/exl_50u/envs/DINAmodel/patches/0001-dina-plant-v3.patch
```

**不打补丁的后果**：

- 旧版 plant 会**静默忽略** `pf34_connect`，PF3/PF4 仍然是断开的。S1 冒烟测试中的 `pf34_connected_in_plant` 检查会因此失败。
- 旧版 plant 仍然会读取 `DINA_RUN_DIR` 作为工作目录。FusionControl 一侧的 `plant_env()` 已经去掉了这个变量，所以训练结果目录不会被删除；但其他直接启动 plant 的脚本仍然有风险。
