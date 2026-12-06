# 在线三层 KV 实测

RTX 5070 Laptop 8GB，WSL2 Linux，Qwen/Qwen3-0.6B BF16，Transformers 5.23.0。
模型 revision：`c1899de289a04d12100db370d81485cdf75e47ca`。每组五个独立进程，轮换顺序；
每个进程另用 63/3/65/1/1 token 分块，逐位核对每次 forward 最后一个 token 的完整词表 logits。
正式 decode 核对全部生成 token ID；分支核对每次 forward 最后 token 的词表 logits 摘要。
这些验证不覆盖所有位置 logits 或公开任务质量。
正式计时包含 cache 建立、场景执行及 pending I/O drain；模型加载、验证、预热、
输出哈希和 cleanup 不计入。trace 单独运行，不用于性能统计。

| 场景 / context | 模式 | n | 完整秒：中位数 (最小–最大) | decode token/s | GPU peak MiB | CPU 核当量 | 结束 PSS MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| branches / 2048 | dynamic_gpu | 5 | 0.835 (0.754–1.118) | — | 5444.6 | 0.87 | 1737.7 |
| branches / 2048 | paged | 5 | 3.756 (3.720–4.057) | — | 1198.0 | 3.96 | 1926.0 |
| branches / 2048 | tiered_constrained | 5 | 4.754 (4.577–4.926) | — | 1352.4 | 1.75 | 1780.8 |
| branches / 2048 | tiered_direct | 5 | 6.482 (6.269–7.110) | — | 1352.4 | 1.44 | 1780.7 |
| branches / 2048 | tiered_hot | 5 | 0.911 (0.840–1.003) | — | 1585.2 | 0.98 | 1780.9 |
| decode / 2048 | dynamic_cpu_offload | 5 | 1.568 (1.524–2.110) | 15.24 | 1206.3 | 0.93 | 2819.9 |
| decode / 2048 | dynamic_gpu | 5 | 0.587 (0.572–0.740) | 43.91 | 1416.8 | 0.96 | 1737.4 |
| decode / 2048 | paged | 5 | 3.699 (3.610–3.836) | 5.99 | 1198.3 | 3.95 | 1821.0 |
| decode / 2048 | tiered_constrained | 5 | 4.757 (4.604–5.241) | 4.70 | 1238.8 | 1.78 | 1776.5 |
| decode / 2048 | tiered_direct | 5 | 6.405 (5.886–6.736) | 3.33 | 1238.8 | 1.45 | 1776.4 |
| decode / 2048 | tiered_hot | 5 | 0.849 (0.771–0.967) | 28.10 | 1471.6 | 1.00 | 1776.5 |

decode 是单会话 2048 token 前缀、16 个输出 token；分支是共享前缀后保留四个分支，
每分支保存 root/A/B，回访 A/B 并执行 probe。分支秒数不能转换成 decode token/s。
GPU peak 包含权重、池、workspace 和快照；PSS 为结束快照，不能当成进程主存峰值。

| 场景 | 模式 | GPU 满页驻留命中率 | SSD 读取 MiB | read 调用 | GPU 降级 / 提升页数 | 主机阻塞式 poll 秒 | 共享引用节约 MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| branches | paged | — | 4364.0 | 4364 | — | — | 3584.0 |
| branches | tiered_constrained | 14.9% | 3570.5 | 4300 | 4022 / 3254 | 1.785 | 3584.0 |
| branches | tiered_direct | 14.9% | 3572.0 | 4381 | 4022 / 3254 | 3.326 | 3584.0 |
| branches | tiered_hot | 100.0% | 0.0 | 0 | 0 / 0 | 0.000 | 3584.0 |
| decode | paged | — | 4140.0 | 4140 | — | — | 0.0 |
| decode | tiered_constrained | 14.9% | 3398.2 | 4111 | 4022 / 3254 | 1.713 | 0.0 |
| decode | tiered_direct | 14.9% | 3398.5 | 4172 | 4022 / 3254 | 3.116 | 0.0 |
| decode | tiered_hot | 100.0% | 0.0 | 0 | 0 / 0 | 0.000 | 0.0 |

阻塞式 poll 包含完成处理与校验，不是 GPU stall；— 表示未测量，不能据此宣布达到“GPU 迁移等待下降 30%”。
GPU 满页驻留命中率为 gather 页表查询的 gpu_hits/reads，不含私有尾页，不等同 token 前缀命中率。
payload 池、临时输出和 checkpoint 预算分别计量；Python index 只有基数约束和浅层计量。
`tiered_hot` 按完整前缀配置 GPU 池；受限路径 GPU/CPU 各 32MiB，I/O 池 4MiB，
workspace/checkpoint 各 128MiB，总量不能只用 32MiB 描述。O_DIRECT 仅绕过 guest page cache，
不证明冷 NAND；未使用在线 io_uring 或 GPUDirect。

## fork 与回滚

| 模式 | 每轮 fork 中位数 ms | 每轮 rollback 中位数 ms | 逻辑 fork / rollback 命中数 |
| --- | ---: | ---: | ---: |
| dynamic_gpu | 2.508 | 6.715 | — |
| paged | 1.930 | 2.336 | 4 / 12 |
| tiered_constrained | 1.046 | 2.759 | 4 / 12 |
| tiered_direct | 1.157 | 3.045 | 4 / 12 |
| tiered_hot | 1.757 | 4.124 | 4 / 12 |

操作延迟先按每轮取中位数，再对五轮取中位数。逻辑命中是显式句柄复用，
不等于 GPU/CPU 驻留命中或零 I/O。共享引用节约包含 checkpoint 的重复引用，不能当作 RSS 降幅。
本矩阵未覆盖独立请求的自动前缀哈希匹配、服务级并行或最大上下文。

## 门槛结论

- decode：热页路径完整耗时相对 GPU 原生为 1.45 倍；5% 快速路径门槛未通过；同步分页 / 受限三层的完整耗时比为 0.78 倍。
- branches：热页路径完整耗时相对 GPU 原生为 1.09 倍；5% 快速路径门槛未通过；同步分页 / 受限三层的完整耗时比为 0.79 倍。

单个 2K 小模型组不能证明 1.2 倍
主矩阵几何平均、两倍有效上下文、生产 P95 或官方得分。vLLM、真实混合 QSA、
第二类硬件与八小时服务长跑均未由这些结果验收。

原始样本：[linux-tiered-decode-5070-20261206.json](../benchmarks/linux-tiered-decode-5070-20261206.json)、[linux-tiered-branches-5070-20261206.json](../benchmarks/linux-tiered-branches-5070-20261206.json)。

复现与预算口径见 [在线三层缓存](online-tiered-cache.md)。


## 保留的组合改动前对照

下列初版同样各五轮，所有输出通过验证。它使用相同模型、前缀和主要预算，
但包含短衰减窗口、全表择优和逐页 H2D 等旧实现；这是组合改动前后比较，
不能把差异全部归因于某个内核，也不是单因素显著性实验。初版没有记录原生库二进制 SHA，
保留其构建源文件 SHA；当前正式矩阵另记录实际加载的库摘要。

| 场景 / 受限 buffered | 旧版完整秒 | 当前完整秒 | 旧版 GPU 提升页数 | 当前 GPU 提升页数 |
| --- | ---: | ---: | ---: | ---: |
| decode | 6.026 | 4.757 | 16678 | 3254 |
| branches | 6.762 | 4.754 | 17574 | 3254 |

原始负结果保存在 `benchmarks/*before-admission*20261206.json`。
[恢复补丁](../benchmarks/patches/tiered-before-admission.patch)从冻结的 b9d7852 源码归档恢复该旧实现，
可逐文件核对旧报告中实际源码的 SHA256。原始清单另含早期 macOS 归档的 `._*`
AppleDouble 元数据摘要；保留原始 JSON，但这些二进制元数据不作为源码发布或执行。
另有调试中止和失败试跑保留在测试工作目录，未纳入正式五轮。
