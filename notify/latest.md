# 部署包改为 400–500 ms 常值目标，fge 跑满 100 步

- 分支 deploy/s1-it1080-mpc-format，提交 bcb2e71a2fa74929befb99f914dd1f2293f51ac9。
- 目标照 hfm_control/default_config/default.py：常值 Ip 500 kA、Rmin 0.332、Rmax 1.278、κ 1.927，max_steps=100。yml 仍与示例逐字节相同。无噪声、无延迟。
- fge 跑满 100 步。图：results/s1-fge 提交 eed6d02，media/s1-fge/mpcfmt_400_500ms.png。
