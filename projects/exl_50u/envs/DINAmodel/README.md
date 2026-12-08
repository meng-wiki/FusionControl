# DINAmodel — 自包含 DINA plant（Docker）

拉镜像 → 起容器 → Python socket 客户端，和 HFM 同一套路。

| 项 | 值 |
|---|---|
| 镜像 | `dina-plant:latest` |
| 训练炮 | 14488 / 14793 / 14794，**700 ms** equil resume |
| 验证 / 测试 | 14795 / 14079，同一 700 ms 存点 |
| 协议 | TCP `INIT / RESET / STEP / EXIT` |
| 动作 | 11 维电压（CS+PF1..PF10）；VS 由 plant 内 PID |
| 观测 | `Ip, Rmin, Rmax, kappa, time_ms, VS_V, I_PF, ...` |

镜像内已打入：`libdina.so`、socket server、五炮 template、green、`imp/`、700 ms 存点（含 `vs_pid_state.json`）。容器启动不挂宿主机目录。

## 其他人：三步跑起来

### 1. 拉镜像

```bash
docker pull crpi-1xpztxg2v2hhh8ly.cn-beijing.personal.cr.aliyuncs.com/mengwq/dina_plant:latest
docker tag  crpi-1xpztxg2v2hhh8ly.cn-beijing.personal.cr.aliyuncs.com/mengwq/dina_plant:latest \
            dina-plant:latest
```

### 2. 起 plant

```bash
cd projects/exl_50u/envs/DINAmodel
python3 scripts/start_plants.py start -n 4 -p 5560 -m 4G
python3 scripts/start_plants.py status
# 停：python3 scripts/start_plants.py stop
```

### 3. Python 交互

```python
from dina_predictor import DinaWarmStartPredictor
import numpy as np

p = DinaWarmStartPredictor(config={"host": "127.0.0.1", "port": 5560})
obs = p.reset(shot=14795)          # time_ms ≈ 700
obs = p.step(np.zeros(11))
p.close()
```

冒烟（隔离端口）：

```bash
python3 scripts/smoke_selfcontained.py --start --port 5570 --steps 5
```

## 构建机

先在 DINA 仓库生成五炮 700 ms 存点（含 VS PID 状态）：

```bash
cd /path/to/DINA/python/exl-50U
./prepare_plant_checkpoints.sh 700
```

再打包镜像：

```bash
cd projects/exl_50u/envs/DINAmodel
export DINA_ROOT=/path/to/DINA
python3 scripts/start_plants.py build
python3 scripts/start_plants.py push
```

覆盖路径：`DINA_ROOT`、`CHECKPOINT_DIR`、`DINA_PLANT_IMAGE`、`DINA_PLANT_REGISTRY`。

## 注意

- `start -n N` 会先删掉同前缀容器（默认 `dina_plant_*`）。
- 同一 TCP 连接不要二次 RESET；客户端每次 `reset()` 会重连。
- 续跑必须带上 `vs_pid_state.json`，否则 VS PID 积分/微分从零开始。
