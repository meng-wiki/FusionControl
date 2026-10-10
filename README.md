# notify 分支：推送即通知

本分支是独立的孤儿分支，只用于给 @meng-wiki 发邮件通知，不包含项目代码，也不要合并到 `main`。

## 用法

1. 把要通知的内容写进 `notify/latest.md`（Markdown）。
2. 提交并 push 到 `notify` 分支：

   ```bash
   git add notify/latest.md
   git commit -m "通知标题" -m "可选的正文"
   git push origin notify
   ```

3. workflow `.github/workflows/notify.yml` 会以 github-actions[bot] 身份在 issue「训练通知」（label `notify`，不存在时自动创建）下发一条评论，开头 @meng-wiki，内容为 commit 标题 + 正文 + `notify/latest.md`。GitHub 随即给 meng-wiki 发邮件。

## 前提

- 仓库已启用 Actions 与 Issues。
- 账号 Settings → Notifications 中 "Participating, @mentions and custom" 勾选了 Email，且通知邮箱正确。
