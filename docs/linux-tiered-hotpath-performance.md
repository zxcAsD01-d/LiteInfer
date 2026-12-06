# KV 热路径优化：交错独立进程实测（2026-12-06）

RTX 5070 Laptop 8GB / WSL2 Linux；Qwen3-0.6B BF16，模型 revision、预算、
框架和原生库与首轮固定。新版 55 个样本，旧版三种 tiered 模式 30 个样本，共 85 个。
每组五轮，旧/新相邻交错并轮换顺序；两版使用同一个实际编译库。
每个进程另做 63/3/65/1/1 token 验证，逐位比较每次 forward 最后 token 的完整词表
logits。正式 decode 比较所有生成 ID，分支比较每次 forward 最后 token 的 logits 摘要。
所有模式、版本及轮次交叉核对输出；不代表所有位置 logits 或公开任务质量验证。
计时包括 Cache 创建、prefill、场景执行和 pending I/O drain，排除加载、独立验证、
模型预热、输出哈希和 cleanup。沿用已有 Triton 磁盘编译缓存，未测冷编译启动。

| 场景 | 新版模式 | n | 完整秒：中位数 (最小–最大) | decode token/s | GPU peak MiB | CPU 核当量 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| branches | dynamic_gpu | 5 | 0.850 (0.787–0.896) | — | 5444.6 | 0.87 |
| branches | paged | 5 | 3.729 (3.585–4.267) | — | 1198.0 | 3.96 |
| branches | tiered_constrained | 5 | 4.945 (4.814–5.117) | — | 1352.5 | 1.73 |
| branches | tiered_direct | 5 | 6.276 (6.091–6.979) | — | 1352.5 | 1.44 |
| branches | tiered_hot | 5 | 0.828 (0.779–0.895) | — | 1585.3 | 0.98 |
| decode | dynamic_cpu_offload | 5 | 1.617 (1.590–1.911) | 14.40 | 1206.3 | 0.92 |
| decode | dynamic_gpu | 5 | 0.580 (0.524–0.636) | 40.88 | 1416.8 | 0.96 |
| decode | paged | 5 | 3.813 (3.575–4.108) | 5.89 | 1198.3 | 3.94 |
| decode | tiered_constrained | 5 | 4.792 (4.423–4.983) | 4.56 | 1238.9 | 1.78 |
| decode | tiered_direct | 5 | 6.429 (6.067–6.909) | 3.43 | 1238.9 | 1.46 |
| decode | tiered_hot | 5 | 0.720 (0.631–0.766) | 35.90 | 1471.6 | 1.00 |

## 同轮旧版对照

| 场景 | 模式 | b9d7852 完整秒 | 新版完整秒 | 耗时变化 | 逐轮旧/新耗时比范围 |
| --- | --- | ---: | ---: | ---: | ---: |
| decode | tiered_hot | 0.812 | 0.720 | -11.3% | 0.976–1.304 |
| decode | tiered_constrained | 4.572 | 4.792 | +4.8% | 0.918–1.103 |
| decode | tiered_direct | 6.955 | 6.429 | -7.6% | 0.943–1.148 |
| branches | tiered_hot | 0.954 | 0.828 | -13.2% | 0.957–1.363 |
| branches | tiered_constrained | 4.848 | 4.945 | +2.0% | 0.894–1.043 |
| branches | tiered_direct | 6.353 | 6.276 | -1.2% | 0.977–1.161 |

负值表示耗时减少。每组仅五个独立进程；逐轮范围展示波动，不宣称统计显著性。
组合改动包含批量页访问、延迟堆刷新、逐层页表复用及单 token 尾页/gather 融合，
不能把组合收益全部归因于某个 GPU 内核，也不能称为 Linux 操作系统内核加速。

## 迁移、共享和页表开销

| 场景 | 新版模式 | GPU 满页命中 | SSD 读取 MiB | read 调用 | 阻塞 poll 秒 | 引用节约 MiB | 页表上传 / 复用 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| branches | tiered_constrained | 14.9% | 3571.8 | 4318 | 1.760 | 3584.0 | 260 / 190 |
| branches | tiered_direct | 14.9% | 3570.8 | 4279 | 3.116 | 3584.0 | 260 / 190 |
| branches | tiered_hot | 100.0% | 0.0 | 0 | 0.000 | 3584.0 | 308 / 336 |
| decode | tiered_constrained | 14.9% | 3398.2 | 4111 | 1.699 | 0.0 | 212 / 222 |
| decode | tiered_direct | 14.9% | 3398.5 | 4172 | 3.146 | 0.0 | 212 / 222 |
| decode | tiered_hot | 100.0% | 0.0 | 0 | 0.000 | 0.0 | 196 / 420 |

阻塞 poll 含完成处理与校验，不是 GPU stall。GPU 满页命中为 gpu_hits/reads，
不含私有尾页。页表上传/复用是各会话工作区的计数之和，按每轮聚合后取中位数。

## 验收结论

- decode：热页路径 / 原生 GPU 完整耗时为 1.241 倍，5% 门槛未通过；同步分页 / 受限三层耗时比为 0.796 倍。
- branches：热页路径 / 原生 GPU 完整耗时为 0.974 倍，5% 门槛通过；同步分页 / 受限三层耗时比为 0.754 倍。

这仍是 2K、单会话、一个真实小模型的矩阵；未验收 1.2 倍主矩阵几何平均、
GPU 迁移等待下降 30%、两倍有效上下文、vLLM 原生块集成、QSA 混合状态或八小时服务长跑。
逐块监控继续记录每次访问及时间；延迟堆刷新不会跳过热度更新。GPU 页表按层复用，
映射变化时重新上传；其 GPU/锁页 CPU 字节均计入 workspace 预算。
满页仍是不可变共享页，私有尾页仅在不封口的单 token 更新中走融合内核。

## 证据与边界

GPU peak 含模型与所有池；页表复用命中不是 KV 内容或 token 前缀命中。
共享节约为引用计数推算的 payload 字节，不能当作 RSS 降幅。
SSD 仍是 guest ext4 上的后台 POSIX 向量 I/O，O_DIRECT 不证明冷 NAND。
未测能耗，不把瞬时功率换算成每 token 能耗。新路径继续显式选择。
历史 55 样本保持原始 JSON；分别对照 b9d7852 与新版源码归档核验，不把旧证据绑定到新树。
独立测试后审计再次核对模型、两版源码、原生库与运行器摘要，并封存四份原始报告的 SHA256。
新版源码归档 SHA256：`052d714c95324c2f0777e3449de1662931531a1be8972b573f3163c2691195bd`。

- [linux-tiered-decode-hotpath-5070-20261206.json](../benchmarks/linux-tiered-decode-hotpath-5070-20261206.json)
- [linux-tiered-decode-b9d7852-5070-20261206.json](../benchmarks/linux-tiered-decode-b9d7852-5070-20261206.json)
- [linux-tiered-branches-hotpath-5070-20261206.json](../benchmarks/linux-tiered-branches-hotpath-5070-20261206.json)
- [linux-tiered-branches-b9d7852-5070-20261206.json](../benchmarks/linux-tiered-branches-b9d7852-5070-20261206.json)
- [linux-tiered-hotpath-audit-5070-20261206.json](../benchmarks/linux-tiered-hotpath-audit-5070-20261206.json)
