# DINA 补丁（备用）

**主路径已经不是打补丁**：DINA 的 v3 改动已推到分支 `cursor/plant-overrides-pf34-eaab`（PR：https://github.com/meng-wiki/DINA/pull/1 ），直接 clone 这个分支即可（合并后改用 `main`）：

```bash
git clone -b cursor/plant-overrides-pf34-eaab https://github.com/meng-wiki/DINA.git DINA
```

本目录的 `0001-dina-plant-v3.patch` 包含该分支相对 DINA `01e1c81` 的全部提交（plant 改动 + 文档修订），只在无法访问该分支时备用：

- `python/exl-50U/plant_server.py`：
  - 会话工作目录改为 `DINA_PLANT_WORK_DIR/run_<pid>`，不再读取 `DINA_RUN_DIR`；
  - 新增 RESET 参数 `dina_overrides`、`pf34_connect`、`pf34_res_ohm`。
- `python/exl-50U/README_RL_plant.md`：DINA 侧的编译、检查点生成和 plant 协议说明。

本仓库 `docker/context/python/exl-50U/plant_server.py` 中的副本与补丁后的版本完全一致。

备用用法（在 DINA 仓库根目录、`01e1c81` 或之后的 main 上）：

```bash
cd ../DINA            # 与 FusionControl/ 并列
git am ../FusionControl/projects/exl_50u/envs/DINAmodel/patches/0001-dina-plant-v3.patch
```

**DINA 不含这个改动的后果**：

- 旧版 plant 会**静默忽略** `pf34_connect`，PF3/PF4 仍然是断开的。S1 冒烟测试中的 `pf34_connected_in_plant` 检查会因此失败。
- 旧版 plant 仍然会读取 `DINA_RUN_DIR` 作为工作目录。FusionControl 一侧的 `plant_env()` 已经去掉了这个变量，所以训练结果目录不会被删除；但其他直接启动 plant 的脚本仍然有风险。
