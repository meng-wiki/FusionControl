# S 种子 1 部署包已按 MPC 示例重做，fge 跑通

- 分支 deploy/s1-it1080-mpc-format，提交 f46513e6f408ddeb38a8c53a569d229b4da86332。
- 包在 projects/exl_50u/20440_s1_it1080V1/：default_config 六个文件、assets 四个文件、README，和 20440_isoflux_mpcV1 同一结构。没有单独的控制器类或运行脚本。
- 控制器用 codeup 的 RayController，S 导出为 onnx。上一步指令电压和中心差分 dref 由 system.py 里两个插件算子提供，README 已写明。
- fge 20440、150 ms、500 步、hfm 噪声加 3 ms 延迟：2.41 / 2.30 / 4.59 / 5.49 %，与参考一致到小数第 5 位。
- run_system.py 不固定随机种子，同事每次跑噪声会不同。
