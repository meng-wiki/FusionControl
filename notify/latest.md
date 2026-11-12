提交：0dde6ded4f96de46fe976dc550c86d572f9c6350
分支：cursor/allstarts-20561-r19-impl

从第 481 轮更新起（环境步 ≥ 460800，常数 LR_DROP_STEP），CAPS 空间项仍对 28 列整块抽 σ=0.05 的噪声，再把策略观测第 25、26、27 列 z_Ip、z_Rmin、z_Rmax 乘 0。其余 25 列照旧，λ=2 不变。随机数消耗与 r17 相同。快验仍评原始检查点，不做 SWA。学习率日程不改。

开训前预检（只读 r17 的 checkpoint_000095 / checkpoint_000103，第 480 与第 520 轮）：
第 480 轮三路平顶积分门打开比例 ip=1.0000，rmin=1.0000，rmax=1.0000。不是都 < 0.2，按表开训。
caps_z_sq、caps_err_sq、积分列份额只记录，不设门槛。
预检结果：/home/nkuai/data/workarea/dina-20561-r19-results/precheck/caps_precheck.csv
/home/nkuai/data/workarea/dina-20561-r19-results/precheck/caps_precheck.json

没有推 main，没有开 PR，没有合并 notify。
