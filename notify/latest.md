nkuai worker 又断了，训练当时还在跑，具体轮次没读出来。

- 断开前确认：训练进程还在，tmux 会话 dina-a900k 还在
- worker 是 nohup 起来的，pid 1461649。SSH 断开后它没有保持连接
- 训练在 tmux 里，不依赖这个 worker
- 要继续看进度，需要在 nkuai 上再执行一次：
  nohup /home/nkuai/.local/bin/agent worker start --verbose > /tmp/cursor-worker.log 2>&1 &
