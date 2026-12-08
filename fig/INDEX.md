# DINA 模拟图（2026-12-08 凌晨，北京时间）

这 5 张是 2026-12-08 00:15–00:34（北京时间）写在 nkuai 上、图题与坐标能对上孟确认范围的图。绘图脚本没有留在磁盘上，时间窗和对比量按图题、坐标轴和图例。

磁盘上没有 14488、14793、14794 的单独「模拟对实验」png。`DINA/python/runs/exl-50U/t1200/{14488,14793,14794}/results/evolution_summary.csv` 的 mtime 是 2026-12-07 22:31–22:33（北京时间），不在这批图里，没有收进本分支。更早的 `full_compare_plasma.png`（2026-10-08）也没有收。

`sim-20561-1190.png` 与 `fc-sim-two-shot-plots/media/sim-vs-exp-20561.png` 逐字节相同，只保留前一个文件名。未收入的早期版本：`sim-20561.png`（图题画到 t_exp 700 ms，没有「drawn to 1190 ms」）、`sim-te.png` / `sim-ne.png` / `sim-eccd.png`（图题为 t_dina 0–1200 ms，20561 未截到 1190 ms）。

时间下面凡写「生成」都是 agent store 里该字节第一次落盘的 mtime，已换成北京时间（UTC+8）。

## sim-14795.png

- 炮号：14795
- 模拟器：旧版 DINA。库 `/home/nkuai/data/workarea/DINA/python/core/libdina.so`，运行目录 `/home/nkuai/data/workarea/DINA/python/runs/exl-50U/run_14795`。`/tmp/dina-14795-t1200.log` 开头记下旧解析器跳过 `machine.device_revision`、`ip_control`、`transport.ne_external_profile`，所以这次喂进去的是带这三项的 codeup 新 yaml，不是 2026-09-24 那份旧 yaml（`DINA/python/exl-50U/config/14795.yaml`，sha256 `2f783a0def00f397b93a89754f93802942b3c80ea9335a7835068adf8d822805`，15335 字节，没有这三项）。运行目录里没有留下当时的 yaml 副本。现在盘上带这三项的两份 14795 yaml 是：`imas-e3442f6-clean/python/exl-50U/config/14795.yaml`（sha256 `09a884b94b359cdea4cda1ef68343b0de142f4d0e11226087d773f9599f4dd90`，15747 字节）和 `dina-imas-c75053e/python/exl-50U/config/14795.yaml`（sha256 `0a8ea02e48867ac7…`，15770 字节，与稍后的 `/tmp/codeup-14795.yaml` 相同）。不能从日志断定当时用的是哪一份。
- 生成时间：2026-12-07 23:55:13 北京时间
- 原始路径：`/home/nkuai/.local/state/cursor/agent-stores/cursor_agent_stores/bc-f136d511-ca95-4895-b0f4-1db35007c135/files/media/sim-14795.png`。同字节副本：`/home/nkuai/data/workarea/fc-sim-two-shot-plots/media/sim-14795.png`（2026-12-08 00:03:09 北京时间）
- 曲线来源：`DINA/python/runs/exl-50U/run_14795/results/evolution_summary.csv`，mtime 2026-12-07 23:47:37 北京时间，最后一点 t_dina 1202 ms、t_exp 701 ms
- 图上设置：图题 `14795 old DINA sim vs exp t_exp -500 to 700 ms`。横轴 t_exp，约 −500 到 700 ms。对比量：Ip（kA，sim/exp）、Rmin/Rmax（m）、Zmag（m）、κ

## sim-20561-1190.png

- 炮号：20561
- 模拟器：IMAS 新模拟器。运行目录 `/home/nkuai/data/workarea/imas-e3442f6-clean/python/runs/exl-50U/run_20561`，库 `imas-e3442f6-clean/python/core/libdina.so`，Green/机器为 v58_7。日志 `/tmp/dina-20561-t1200.log`
- yaml：`imas-e3442f6-clean/python/exl-50U/config/20561.yaml`，sha256 `a335d54213134d5ae3563eaf830e2fb3d33c1751b755caa2c69857cb0d92e8f7`，15566 字节。与 `dina-imas-c75053e/python/exl-50U/config/20561.yaml` 逐字节相同
- 生成时间：2026-12-08 00:15:21 北京时间（先写成 `sim-vs-exp-20561.png`，00:29:08 再以 `sim-20561-1190.png` 存了一份，字节相同）
- 原始路径：`/home/nkuai/.local/state/cursor/agent-stores/cursor_agent_stores/bc-f136d511-ca95-4895-b0f4-1db35007c135/files/media/sim-vs-exp-20561.png`。同字节：同目录 `sim-20561-1190.png`，以及 `fc-sim-two-shot-plots/media/sim-20561-1190.png`（00:35:23 北京时间）
- 曲线来源：`imas-e3442f6-clean/python/runs/exl-50U/run_20561/results/evolution_summary.csv`，mtime 2026-12-07 23:46:16 北京时间，最后一点 t_dina 1193 ms、t_exp 692 ms
- 图上设置：图题 `20561 sim vs exp evolution through t_dina 1193 ms, drawn to 1190 ms (t_exp 690 ms)`。横轴 t_exp。对比量：Ip、Rmin/Rmax、Zmag、κ（sim 对 exp）。图上标了 t_dina 800 / 1000 / 1190 ms 的 Z、κ、Rmin、Rmax

## sim-te-1190.png / sim-ne-1190.png / sim-eccd-1190.png

三张都是五炮叠在一张上，不是模拟对实验。图例炮号：14488、14793、14794、14795、20561。图题写明 20561 收到 t_dina 1190 ms。前一版（00:03 北京时间，文件名不带 `-1190`）图题写的是 `yaml`、`t_dina 0–1200 ms`；1190 这版是在那之后改截断的，脚本未保存，yaml 路径不能从文件名反推到唯一一份。

- 生成时间：2026-12-08 00:33–00:34 北京时间（store 里不带 `-1190` 的同字节文件在 00:33，带 `-1190` 的在 00:34）
- 原始路径：`.../files/media/sim-te-1190.png`、`sim-ne-1190.png`、`sim-eccd-1190.png`（同一 agent store 的 media）。副本在 `fc-sim-two-shot-plots/media/` 下同名文件，mtime 2026-12-08 00:35:23 北京时间
- 图上设置：横轴 t_exp（ms），约 −500 到 700 ms。对比量分别是 Te（eV）、ne（10^19 m^−3）、ECCD a_j。五条曲线按炮号，不是 sim/exp 两条

| 文件 | sha256 |
| --- | --- |
| sim-14795.png | `49845b255b347ba58936e49b65354148da3ea8d3571ed9dcb4b2aa684cde4482` |
| sim-20561-1190.png | `dd588dc1781d8ce59731ec332bfda9d3e18ed9c87256cab50d942599068cf0ac` |
| sim-te-1190.png | `d2fcedd98ff5de4d3df601aefdc09be368851c70ae97707ece8ef2f7f360d195` |
| sim-ne-1190.png | `583c733eda5e6c78af72af8e464878233cdd35cfd58c7da07d8640f3532275ad` |
| sim-eccd-1190.png | `01ba3e2ad220e70f9cb726b46d7a8cfcb778d3bcf122814a7814b5c010d5918b` |
