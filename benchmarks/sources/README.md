# 已执行源码快照

`tiered-b9d7852.tar.gz` 固定于提交 `b9d7852effa40204dc3588df1b030b3c584df079`。
包含首轮正式 decode/branches 报告记录的 35 个实际 Python/C 源文件；不包含模型、
编译库、交换数据或 AppleDouble 元数据。压缩包 SHA256：

`80aef11d08459e7d8a1d3d4ebfd55eb1be84cdc46828f5eec491cc1211037d1c`

旧报告的原始 JSON 保持原样。`report_linux_tiered.py --check-sources` 对照此快照核验
每个执行文件，再生成历史性能表；不声称旧报告验证了当前工作树。回归报告也对照同一
快照。`tiered-before-admission.patch` 从此快照恢复更早版本，随后逐文件核验摘要。

新测试应写入独立报告，调用 `verify_sources(data, historical=False)` 核对当前源码。
后续版本也须保留其实际执行源码，不能只替换旧 JSON 中的摘要。

`tiered-hotpath-20261206.tar.gz` 包含后续热路径测试的 35 个工作源码及实际交错运行器，
共 36 个文件，SHA256 为
`052d714c95324c2f0777e3449de1662931531a1be8972b573f3163c2691195bd`。
`report_linux_tiered_hotpath.py` 同时验证两份源码归档、运行器摘要、85 个输出与配置一致性。
默认对照历史归档；交付时另用 `--check-current` 对照工作树，不能用历史通过代替当前源码验证。
独立测试后审计再次核对模型、两版执行源码、库与运行器，并封存四报告文件摘要；报告生成器
必须同时验证 `benchmarks/linux-tiered-hotpath-audit-5070-20261206.json`，不能替换原始 JSON。
