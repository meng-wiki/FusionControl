allstarts 的 best 控制器已对 14795 和 14079 做完 700–1200 ms 闭环。两炮都没有破裂。诊断图在聊天里。

- best 就是 checkpoint_000093，和 latest 是同一份
- 14795：498 步，到 1200 ms。结束时 Ip 392 kA，目标 375 kA。平顶段 Ip 贴着约 500 kA 的目标
- 14079：498 步，到 1200 ms。结束时 Ip 373 kA，目标 400 kA。750 ms 起 κ 目标 1.7
- 图：media/allstarts-14795-control.png、media/allstarts-14079-control.png，分支 cursor/allstarts-best-plots
