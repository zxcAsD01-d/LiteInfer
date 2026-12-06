# 2GiB 显存与动态预算验收计划

日期：2026-12-06。当前阶段工作记录；未完成项不能作为已有能力宣传。

2GiB 默认指单引擎总显存目标，包含权重、KV 和工作区。独立报告计划预算、PyTorch allocated/reserved 峰值和设备显存采样；软件预算不等于驱动硬隔离，任何实测超额都必须标注。CPU 页池、I/O 暂存、元数据与进程主存另报。调试时 256MiB 启动预留未能把 vLLM 整引擎峰值压到 2GiB，正式矩阵采用更保守预留，实际结果仍以采样验收为准。

| 阶段 | 验收 | 状态 |
| --- | --- | --- |
| 环境 | 5070 独立安装固定版本 vLLM，不更改旧 PyTorch/Transformers；记录依赖与磁盘余量 | 已安装 vLLM 0.34.0，已完成真实引擎调试推理 |
| 动态预算 | 在 forward 边界实际释放/扩张 GPU 页池；不能只调逻辑水位；保留页身份、分支及 checkpoint | 已实现，最终 Linux/CUDA 回归 96 项、0 跳过；包含页池缩放及 fork/rollback logits 验证 |
| 通用接入 | 使用 vLLM 原生块与公开扩展点；启用原生 prefix cache，并保留原生卸载作为对照 | 真实工厂接口测试 3 项通过；4GiB 历史组及 2GiB 调优组各 12 次均完成且输出一致。2GiB 组峰值增量 1862–1863MiB，但 SSD 重访/回滚/分叉仍慢于原生重算 |
| 固定预算 | 2K/8K/16K/32K、1/4 会话；显存不足、超时、拒绝均计入结果，禁止只统计成功样本 | 24 个容量点、18 个性能尝试、8 个大预算参考已收集；完成的 26 个 HF 样本均匹配参考输出。32K 两种分层模式均超时，多会话大容量点明确拒绝 |
| 动态压测 | 同一活跃 KV 生命周期内收缩、扩张；记录切换停顿、实际释放和后续推理正确性 | 完成 64→16→0→32→64MiB 页池切换；归零步骤实际释放 16MiB。容量组 8K 单会话动态样本峰值增量 2254MiB，未通过 2GiB；不能用其他成功轮次覆盖 |
| 交付 | 原始结果、实际配置与源码/模型摘要、可再生性能表、回归及 CI | 正式矩阵 89 次尝试、退出码探针 2 次、存储微基准 120 行均已收集，保留失败；双次独立核验及依赖恢复完成，可再生表已生成，提交后运行 CI |

```mermaid
flowchart TD
    A[forward 边界收到新预算] --> B[检查预算与会话状态]
    B --> C[等待相关 GPU/I/O 完成]
    C --> D[将 GPU 独占页安全下沉至 CPU/SSD]
    D --> E[释放旧 GPU 页池及无用分配缓存]
    E --> F[按新预算分配池并更新映射代际]
    F --> G[继续推理及分支/回滚校验]
    G --> H[记录实际峰值与预算切换停顿]
```

首轮使用已有固定 Qwen3-0.6B 权重，不下载大模型。vLLM 的静态启动预算、CPU/SSD 前缀卸载和运行时 GPU 池缩容分别验收；分段重启引擎不能冒充同一活跃会话的动态预算切换。长上下文正确性与性能分开计时，不能将 HF 与 vLLM 的不同 attention 数值误差直接判为缓存损坏。

本轮原生 vLLM 与外部 SSD 的两个新增退出码探针均为 0，输出一致且采样预算通过；旧矩阵不补造退出码。WSL/PyTorch OOM 原文中的异常进程占用数字不作为测量，预算判断使用设备采样及单独的 torch allocated/reserved 字段。

## DeepInfer + 3FS 对标边界

已锁定官方 DeepInfer `68f0edbe7f273b2465303b014a5b763b0d3643df`、3FS `e23f2af4a0c39a4270888737a35a7327a5e59a5d`。
DeepInfer 的 README 将 KV cache system 列为本次开源未包含的生产组件；部署 Q&A 明确 KV 管理与负载均衡代码尚未完整开源。该版本支持 DeepSeek-V4.1-Flash、SM100/Ascend 950，不能假设能在 5070/Qwen3 上直接形成对等基线。

官方部署说明的目标包括跨机器前缀共享、长时间保留、异步读取及按层 H2D 重叠；不能用单卡页池微基准宣称超过完整服务。当前 5070 WSL 未暴露 RDMA 设备，也没有已部署的 3FS 集群。对其生产 KV 管理器的性能结论保持“未测、无法证实超越”。

当前可复现对照分为真实 vLLM 原生引擎、原生 CPU offload、原生 FS tier 和 LiteInfer 外部 SSD tier。单盘存储微基准只衡量相同缓冲区及 I/O 模式下的读写、索引与校验，不替代 DeepInfer + 3FS。

## SSD 历史前缀方案

```mermaid
flowchart TD
    A[vLLM 提供前缀哈希及已锁定 CPU 块] --> B[查询常驻内存索引]
    B -->|已写好| C[锁定 SSD 槽位并批量读取]
    B -->|正在写| D[返回 RETRY]
    B -->|不存在| E[按框架规则重新计算]
    F[后台保存前缀] --> G[按容量淘汰未锁定 LRU 槽位]
    G --> H[分配槽位及新代际]
    H --> I[后台批量 pwritev 及 CRC32]
    I -->|成功| J[标记 READY]
    I -->|失败| K[显式失败并撤销索引]
    C --> L[完成 I/O 及校验后才释放缓冲区]
```

`PrefixSSD` 使用有界单文件槽位、有界完成队列、内存哈希索引、LRU、代际校验和可选 CRC32。批量按磁盘槽位排序，调用已有 native preadv/pwritev；这是用户态调用 Linux I/O，并非新增内核模块。队列/空间不足返回失败，交给框架回退重算。

`LiteInferSSDTier` 通过 vLLM 0.34.0 的公开 `SecondaryTierManager` 与外部 `module_path` 工厂加载，不修改框架源码。跨独立请求复用由 vLLM 前缀哈希提供；GPU 块及 CPU 缓冲区生命周期仍由框架负责。它用于历史前缀复用，不承诺突破 vLLM 单条活跃序列的 GPU attention 容量。该实验扩展接口锁定版本，不能称为任意版本兼容。

历史数据仅在同一引擎进程生命周期内保留；临时后备文件不提供崩溃恢复、跨进程共享或持久索引。后续持久化需先补模型/布局/租户命名空间、提交日志及恢复一致性。

依赖隔离：HF 环境使用 transformers 5.23.0；vLLM 0.34.0 使用 transformers 5.22.2，禁止合并安装可选依赖。正式环境不应依赖内存盘临时包路径；测试环境的临时 CUTLASS 路径必须记录并在测试结束时恢复。

## 复现配置

先确认 GPU 空闲并测量基线；不要照抄本机的 13MiB。SSD 工作目录至少准备 3GiB 可用空间，同时保留依赖和日志余量。所有 GPU 样本串行运行，不并发启动两组矩阵。下列变量指向已安装的两个独立环境和固定 revision 的本地模型：
本轮测试期间临时将约 483MiB CUTLASS 包放在内存盘以腾出空间，测试后经 705 个文件/目录校验恢复原位并删除临时副本。恢复后磁盘只剩约 1.99GiB，低于完整 2GiB 后备文件加 256MiB 余量；不释放其他文件就无法原样重跑全部 SSD 容量点。未删除旧模型或其他项目。

```sh
export PYTHONPATH=backends/linux
export HF_PYTHON=.venv-hf/bin/python
export VLLM_PYTHON=.venv-vllm/bin/python
export MODEL_DIR=/path/to/fixed/Qwen3-0.6B
export IDLE_MIB=13  # 必须替换为当前机器实测空闲值

"$HF_PYTHON" scripts/benchmark_linux_budget.py \
  --model-dir "$MODEL_DIR" --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --vllm-python "$VLLM_PYTHON" --idle-baseline-mib "$IDLE_MIB" \
  --contexts 2048 8192 16384 32768 --sessions 1 4 \
  --modes hf_gpu tiered tiered_dynamic --pool-mib 64 --resize-mib 16 0 32 64 \
  --trials 1 --output work/budget-capacity.json

"$HF_PYTHON" scripts/benchmark_linux_budget.py \
  --model-dir "$MODEL_DIR" --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --vllm-python "$VLLM_PYTHON" --idle-baseline-mib "$IDLE_MIB" \
  --contexts 2048 --sessions 1 --modes vllm vllm_offload vllm_fs vllm_ssd \
  --budget-mib 2048 --vllm-kv-mib 256 --vllm-workspace-mib 64 \
  --cpu-mib 384 --history-churn 4 --trials 3 --output work/budget-history.json
```

容量点仅一轮；性能点将 contexts 改为 2048 8192、sessions 改为 1、trials 改为 3。正确性参考单独使用 hf_reference、budget-mib 7168、全部上下文及会话组合。默认工作区历史对照使用 budget-mib 4096，并省略 vllm-workspace-mib；不能与 2GiB 调优组混合统计。

本轮历史源码分阶段冻结，复现历史数字应使用 JSON 指纹匹配的 benchmarks/sources 归档；直接使用当前源码属于新的实验。快照与最终数据摘要由报告器检查。
