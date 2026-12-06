# Linux SSD KV：C 校验与调度优化

独立 worker，RTX 5070 Laptop / WSL2；Qwen3-0.6B BF16，2048 token 输入、8 token 输出。
总显存增量目标 2048MiB，GPU KV 256MiB，CPU 缓存 384MiB，FlashInfer 工作区配置 64MiB。
每个引擎三轮，顺序交替；每次请求前通过四次真实请求淘汰旧前缀。下表均为中位数。

## 为什么曾经接近慢一倍

1. 恢复的不是 token 文本，而是所有相关层的 KV：本组重访/回滚/分叉分别回读 224/112/168MiB。
   0.6B 模型短前缀的重算很快；恢复必须支付 SSD→CPU、校验、CPU→GPU 和框架晋升/调度成本。
   不能将全部 TTFT 差额归因于 Python，也不能把存储命中等同于延迟收益。
2. 普通 zlib 对 224MiB 大批次约需 51–53ms。原路径在批量 C I/O 返回 Python 后，逐块调用 zlib；
   在紧密轮询压力下，反复取得 GIL 会进一步放大耗时。busy/yield 消融证明这一机制存在，
   但它不是实际引擎 GIL 占比的直接测量。C 融合＋libdeflate 同时减少语言边界往返和 CRC 成本。
3. 外部 offload 连接器本身也有块跟踪、传输和调度成本。本轮加入仅 CPU offload 的独立控制组；
   其结果与 SSD 组分别列出，避免把框架集成开销误当作 SSD 介质带宽不足。

恢复路径：常驻哈希命中 → CPU 块租约 → 有界 worker 队列 → C 读写＋IEEE CRC32 → 完成/校验 → 框架晋升至 GPU。

## 第一阶段：普通 zlib 的 C 融合消融

| 模式 | 成功/预算通过 | 重访 TTFT ms | 回滚 TTFT ms | 分叉 TTFT ms |
|---|---:|---:|---:|---:|
| vllm | 3/3（共 3） | 116.39 | 71.30 | 107.96 |
| vllm_fs | 3/3（共 3） | 157.65 | 100.91 | 165.88 |
| vllm_ssd / python CRC | 3/2（共 3） | 190.68 | 111.74 | 197.47 |
| vllm_ssd / native CRC | 3/3（共 3） | 222.42 | 122.87 | 190.58 |

保留这组负结果；合并 C 调用本身不构成真实推理性能提升证据。

## 第二阶段：libdeflate IEEE CRC32

| 模式 | 成功/预算通过 | 重访 TTFT ms | 回滚 TTFT ms | 分叉 TTFT ms |
|---|---:|---:|---:|---:|
| vllm | 3/2（共 3） | 125.91 | 74.14 | 125.66 |
| vllm_offload | 3/1（共 3） | 219.46 | 115.44 | 243.02 |
| vllm_fs | 3/3（共 3） | 151.88 | 92.75 | 180.28 |
| vllm_ssd / python CRC | 3/3（共 3） | 208.18 | 125.02 | 187.18 |
| vllm_ssd / native CRC | 3/2（共 3） | 194.99 | 103.12 | 159.56 |

表格不丢弃成功但超预算的样本，TTFT 是全部成功样本的中位数；预算通过数单列，不能将超预算结果用于 2GiB 优势主张。

### 预算合格的成对结果

仅比较同轮两条路径都成功且预算通过的 2 对样本；样本较少，不作显著性结论。

| 窗口 | 旧路径 ms | C/libdeflate ms | TTFT 减少 |
|---|---:|---:|---:|
| repeat | 202.56 | 175.93 | 13.1% |
| rollback | 123.95 | 106.38 | 14.2% |
| fork | 184.56 | 155.10 | 16.0% |

## 第三阶段：显式开启 WSL2 pinned memory

所有模式统一配置 --vllm-wsl-pin-memory，在导入 vLLM 前设置其公开开关 VLLM_WSL2_ENABLE_PIN_MEMORY=1。
这是兼容性试验，不是默认设置；本机诊断中的 Python/native 两条路径均出现 CUDA illegal memory access，失败完整保留。
不将开关收益计为 C 收益，也不修改框架源码。

| 模式 | 成功/预算通过 | 重访 TTFT ms | 回滚 TTFT ms | 分叉 TTFT ms |
|---|---:|---:|---:|---:|
| vllm | 3/3（共 3） | 119.68 | 60.95 | 109.87 |
| vllm_offload | 0/0（共 3） | — | — | — |
| vllm_fs | 0/0（共 3） | — | — | — |
| vllm_ssd / python CRC | 0/0（共 3） | — | — | — |
| vllm_ssd / native CRC | 0/0（共 3） | — | — | — |

## 存储阶段分解

每轮 32 块、每块 7MiB，总计 224MiB；每种组合五轮。相同 O_DIRECT、队列深度 8、四 worker。
busy 是故意制造的紧密 Python 轮询；yield 在未完成时休眠 100µs，不代表真实引擎调度频率。
阶段时间为 worker 累加值，不能直接相加解释请求墙钟。Python 路径的 I/O/CRC 计时包含重新获得 GIL 的等待；
C 路径在原生内部计时，另有 bridge_ns 记录绑定与调度余量，不能把它全当作纯 GIL 时间。

### zlib

| batch | 轮询 | CRC 路径 | 读墙钟 ms | 读 CPU ms | I/O 累加 ms | CRC 累加 ms |
|---:|---|---|---:|---:|---:|---:|
| 1 | yield | python | 38.43 | 67.68 | 90.44 | 53.74 |
| 1 | yield | native | 38.97 | 66.89 | 91.69 | 54.03 |
| 1 | busy | python | 158.13 | 214.08 | 275.07 | 268.99 |
| 1 | busy | native | 90.55 | 149.17 | 115.53 | 53.53 |
| 32 | yield | python | 94.86 | 64.30 | 41.39 | 51.39 |
| 32 | yield | native | 94.10 | 63.53 | 41.64 | 52.66 |
| 32 | busy | python | 270.32 | 327.43 | 46.48 | 219.25 |
| 32 | busy | native | 104.52 | 160.03 | 41.42 | 52.09 |

### libdeflate

| batch | 轮询 | CRC 路径 | 读墙钟 ms | 读 CPU ms | I/O 累加 ms | CRC 累加 ms |
|---:|---|---|---:|---:|---:|---:|
| 1 | yield | python | 38.71 | 66.86 | 91.26 | 54.65 |
| 1 | yield | native | 37.63 | 29.45 | 122.17 | 17.62 |
| 1 | busy | python | 143.81 | 199.35 | 267.86 | 259.52 |
| 1 | busy | native | 81.35 | 101.37 | 107.38 | 16.28 |
| 32 | yield | python | 93.07 | 62.21 | 40.60 | 51.39 |
| 32 | yield | native | 56.31 | 22.41 | 40.71 | 15.24 |
| 32 | busy | python | 267.77 | 321.24 | 46.56 | 215.43 |
| 32 | busy | native | 67.89 | 86.24 | 41.78 | 15.21 |

## SSD 真实回读与恢复链路

| 目标窗口 | 旧 CRC 读 MiB | 新 CRC 读 MiB | 旧晋升 ms | 新晋升 ms |
|---|---:|---:|---:|---:|
| repeat | 224.00 | 224.00 | 91.18 | 53.47 |
| rollback | 112.00 | 112.00 | 46.77 | 27.82 |
| fork | 168.00 | 168.00 | 69.70 | 40.38 |

## 正确性与解释边界

- 完整 Linux/CUDA 回归：103 项，零失败、零跳过；vLLM 契约 3 项通过。
- 所有成功样本的冷请求、重访、回滚和分叉输出逐 token 对照原生 vLLM；存储消融额外对照 Python zlib 的全量 CRC。
- 保留全部捕获、退出码、超时及失败；JSON complete 表示收集完成，不等于每项性能门槛通过。
- 显存为 50ms 整卡采样减空闲基线，可能漏尖峰，不是硬隔离；CPU 数据不覆盖完整进程树。
- 原生 FS 为 4 读＋4 写线程且没有等价容量淘汰上限；LiteInfer 四个共享 worker，默认启用 CRC32。
- 仅同一引擎内的历史前缀恢复；没有跨重启持久化、真实 Agent 长跑或 DeepInfer KV＋3FS 对等实测。
- 本组使用 Qwen3-0.6B 常规 attention；不能外推为 Qwen4/QSA 等混合架构的性能结论。
- auto 只在可用 libdeflate 时启用 C 校验；普通 zlib 继续用旧路径，native 可显式用于消融。

- 首次完整回归因构建未启用既有 liburing 而有一项跳过，按失败保留；随后使用已有依赖重建，完整回归零跳过。

- pinned 失败试验后，以 auto CRC、显式关闭 WSL2 pinning 再运行真实引擎恢复探针；结果保存在 pinned 证据的 recovery 字段。

## 证据

所有表格从以下 JSON 和其绑定的源码归档重新生成；不覆盖此前性能表或原始样本。

- benchmarks/linux-c-crc-zlib-5070-20261206.json
- benchmarks/linux-c-crc-fast-5070-20261206.json
- benchmarks/linux-c-crc-pinned-5070-20261206.json


## 独立插桩诊断

诊断逐事件追加 JSON 到同一文件系统，会扰动 I/O 与调度；重访窗口明显慢于正式矩阵。
只用于确认实际任务分段、CRC 路径与完成通知，不用于计算正式 TTFT 或速度提升比例。
下面时间仍是 worker 累加值，不是可直接相加的请求阶段耗时。

| pin | CRC | 窗口 | 每任务块数 | I/O 累加 ms | CRC 累加 ms | 最大完成通知间隔 ms |
|---|---|---|---|---:|---:|---:|
| 0 | python | repeat | 26/4/2 | 557.90 | 56.48 | 0.65 |
| 0 | python | rollback | 16 | 135.76 | 28.11 | 0.96 |
| 0 | python | fork | 24 | 40.62 | 37.54 | 0.95 |
| 0 | native | repeat | 26/4/2 | 1017.59 | 14.08 | 1.34 |
| 0 | native | rollback | 16 | 259.13 | 6.49 | 1.07 |
| 0 | native | fork | 24 | 29.54 | 9.93 | 0.58 |
| 1 | python | error | — | — | — | — |
| 1 | native | error | — | — | — | — |

原始事件、失败、hook 源码摘要及请求窗口保存在 benchmarks/linux-c-crc-diagnostic-5070-20261206.json。
