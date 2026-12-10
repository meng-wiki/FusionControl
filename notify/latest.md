# 上机包已改成独立一套，fge 逐位跑通

- 分支 deploy/s1-it1080-hfm-fge，提交 358ed5dc9c92c95b1b27e76e756dccee61b52514。
- 说明：https://github.com/meng-wiki/FusionControl/blob/deploy/s1-it1080-hfm-fge/README.md
- 运行时不再调用 hfm_control。目录和参数名按 hfm_control，算子、PSM 系数、20440_150 配置和 S 种子 1 第 1080 轮权重都在包内。
- fge 20440、150 ms、500 步、hfm 噪声加 3 ms 延迟：全程 2.41 / 2.30 / 4.59 / 5.49 %，与原先经 codeup 的运行逐位一致。
