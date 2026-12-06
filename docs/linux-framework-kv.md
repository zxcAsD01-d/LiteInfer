# 开源框架 KV 管理与 agent 分支

本页的 Linux 活跃上下文路径扩展开源 Transformers 的公开 Cache 接口；另通过 vLLM 0.34.0 外部 SecondaryTierManager 接入历史前缀 SSD 缓存。不修改框架源文件。macOS/MLX 路线已恢复，相关缓存能力单独验证；本页接口不因此自动支持 macOS。接口属于 v1.1.0 之后的未发布主分支能力。

下文代码与历史分支实验使用同步 BranchingCache。有界在线三层路径为独立 TieredCache，见[在线三层实现](online-tiered-cache.md)、[85 进程交错性能表](linux-tiered-hotpath-performance.md)及[历史五轮性能表](linux-tiered-performance.md)。新增动态 GPU 页池、工作区停放与 SSD 副本回收后，5070 完整回归为 96 项、0 跳过；[本轮预算与 SSD 表](linux-budget-ssd-performance.md)另行验收性能，不用回归通过代替吞吐收益。

vLLM 外部 SSD 路径复用框架原生前缀键、GPU/CPU 块所有权及调度，详见[配置与生命周期](linux-vllm-ssd.md)。其测例包含独立请求的前缀重访、半长回滚和共享前缀分叉，不等于 TieredCache 显式 checkpoint 的零重算恢复，也不能将单条活跃 vLLM attention 任意换出 SSD。原生 GPU、原生 CPU offload、原生 FS 与外部 SSD 分别对照。

## fork、共享与回滚

```mermaid
flowchart TD
    HF[Transformers 模型 forward / Cache.update] --> Root[当前会话 KV]
    Root --> Full[不可变完整页 / PageRef 身份与代际]
    Root --> Tail[会话私有尾页]
    Full --> Fork[fork: 保留页引用 / 复制尾页]
    Tail --> Fork
    Fork --> A[分支 A 追加 / 新页]
    Fork --> B[分支 B 追加 / 新页]
    A --> Check[checkpoint: 页引用 + 有界尾页快照]
    Check --> Rollback[rollback: 恢复引用 / 释放废弃分支]
    Rollback --> Lookup[共享 CPU LRU / 内存哈希索引]
    Lookup -->|未命中| Merge[仅合并连续物理槽位读取 / 逐页校验]
    Merge --> SSD[临时交换文件 / 可选 O_DIRECT]
    Lookup --> GPU[还原当前层历史 / GPU 就位]
    SSD --> GPU
```

`BranchingCache` 继承已验证的 Qwen3/Llama 完整注意力 Cache，完整页不可变，父子会话通过引用计数共享。尾页与 checkpoint 尾页快照独立，追加写入不会改动其他分支。最后一个引用释放后槽位可复用，代际编号避免旧引用命中新分支。父会话关闭不影响仍持有页的子会话。

```python
from pathlib import Path
import torch
from liteinfer_linux.branch_cache import BranchingCache

with BranchingCache(model.config, Path("work/agent-kv"),
                    disk_bytes=1024 * 2**20, cpu_bytes=16 * 2**20,
                    max_tokens=8192, dtype=model.dtype, direct=True) as root:
    with torch.inference_mode():
        model(prefix_ids, past_key_values=root, use_cache=True)
        root.checkpoint("before-tool")
        with root.fork() as alternative:
            model(branch_a_ids, past_key_values=root, use_cache=True)
            model(branch_b_ids, past_key_values=alternative, use_cache=True)
        root.rollback("before-tool")
        model(retry_ids, past_key_values=root, use_cache=True)
```

调用者必须在完整模型 forward 边界操作，保证使用相同模型、位置、mask 与前缀语义；本示例的 token 张量已在模型设备。checkpoint 名称仅在本会话有效，不是跨请求内容哈希。`fork(checkpoint="name")` 从保存状态创建子会话；checkpoint 不自动继承到子会话。一个 Cache 同时只允许一个调用者，独立子会话可分别使用；这些存储线程测试不代表多 CUDA stream 或服务级并行性能通过。

`rollback(name)` 恢复保留的完整页引用和私有尾页，不重算前缀、不重写完整页。后续 attention 仍可能从 CPU/文件重读历史，因此逻辑回滚命中不等于 CPU 命中或零 I/O。`crop(-n)` 按已固定的 Transformers 5.23 契约删除 n 个 token，正值拒绝；跨页截断需要读取被切断页，不能与 checkpoint 恢复成本混为一谈。失败 Cache 先 reset 或关闭，不通过回滚掩盖 I/O 错误。

## 预算、热度与存储读取

- 同族分支共享一个文件、页槽预算和 CPU LRU。默认最多 8 个同时存活会话，每会话最多 4 个 checkpoint、16MiB 尾页快照；页槽耗尽明确报错，不淘汰仍被分支/checkpoint 引用的数据。尾页、scratch、checkpoint、当前层拼接和运行时另计。
- `store.heat(ref)` 返回该完整页成功读取的累计频次及 `monotonic_ns` 最近访问时间；GPU 驻留不可见访问与 attention 权重不在该统计中。元数据随最后一个页引用释放，单调时钟值不能跨进程比较。当前 CPU 使用 LRU；频次是监控证据，尚未用于 GPU 热页迁移决策。
- `fork_hits/rollback_hits` 是显式句柄复用计数，`hits/reads` 是共享 CPU LRU 的实际页命中，`read_calls/read_bytes` 是文件调用与字节；不能把三者相加当命中率。`reference_saved_bytes` 包括 checkpoint 的逻辑引用，不能当作实际 RSS 降幅。
- 合并读取最多在约 1MiB 批次内连接连续物理槽位，保留逻辑返回顺序并逐页 SHA-256 校验。分散槽位按原样读取；不填补空洞放大读取，不声称随机访问也获得顺序吞吐。`coalesce_reads=False` 保留逐页对照。
- O_DIRECT 绕过来宾页缓存，不保证冷 SSD、写入持久化或裸机 NAND 吞吐；当前实现没有内核模块、GPUDirect Storage、在线 io_uring 或异步迁移重叠。已有只读 io_uring 实验未被描述为本路径能力。

## 赛题逐项验收状态

| 要求 | 当前证据 | 尚未完成的验收 |
| --- | --- | --- |
| KV 访问监控与热度 | Transformers Cache 路径上的页级读取频次/最近访问、完整身份哈希与代际隔离；TieredCache 使用衰减频次、recency 和共享价值准入 | 基于真实稀疏层/头选择的适配、监控开销单因素消融 |
| GPU/CPU/SSD 动态迁移 | TieredCache GPU 热页池、pinned CPU 温页池、SSD 冷页、后台 POSIX 批量读写和按层预取；完整 forward 边界可实际缩放 GPU 页池 | 在线可写 io_uring、消除同步 GPU 降级等待、跨层迁移重叠及稳定收益；不能以后台 I/O 等同 GPU 无阻塞 |
| 分配器与集成 | 固定页槽回收、fork/checkpoint 引用共享、私有尾页、分池预算和错误处理；vLLM 外部 SSD tier 复用原生块所有权 | 完整元数据 RSS 硬预算、内外碎片量化、混合尺寸状态、vLLM 活跃上下文换页与服务验收 |
| 少量配置及性能 | Transformers 显式 Cache 参数，不改框架源文件；真实权重、独立进程 A/B 与完整输出校验 | HTTP 服务/通用插件配置、最大有效上下文、生产并发与实际延迟收益 |
| 通用性 | RTX 5070 Laptop / WSL2 CUDA 实测；Qwen3 真实权重与 Qwen3/Llama 小随机模型契约测试 | 第二种真实权重、Intel/AMD 与国产加速器、NVLINK/HCCS，以及真实 QSA/GDN 混合架构 |

不将这些阶段结果描述为整个赛题已完成。当前已实现首个三层闭环，但性能门槛与服务验收独立判定；后续优先消除迁移同步等待并验证完整进程内存，再接入框架原生分页。混合架构接入前必须固定实际模型 ID/revision 与各层状态，当前明确拒绝不受支持架构。

## 复现 agent 工作负载

```sh
python scripts/benchmark_linux_branches.py \
  --model-dir /path/to/local/Qwen3-0.6B-snapshot \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --contexts 512 2048 --branches 4 --trials 3 \
  --output benchmarks/linux-branches-local.json
```

同输入比较 GPU 完整复制、分页重放、共享逐页读取、共享合并读取。各分支先走 A，回滚后走 B，再分别重访 A/B 并做单 token 探测；完整最终 logits 摘要必须相同。全部分页模式 CPU LRU=0、O_DIRECT，以排除内存页命中伪装文件性能。该指标是完整分支工作负载耗时，不能换算宣传为普通 decode token/s。原始运行还包含顺序/打散页读取的独立 3 轮 A/B。

历史实验保留 24 个完整分支样本、12 个文件读取消融样本及当时 18 个执行源码 SHA-256，所有模式/轮次的分支完整最终 logits 摘要一致。CPU/GPU/PSS、文件读写量和负结果见 [agent 分支性能表](linux-branches-performance.md)。这些历史摘要不冒充新增在线三层实现的执行版本。

未来若有样本中断，先检查原进程是否仍在运行。确认已退出后，可用 `scripts/resume_linux_branches.py --input <原始JSON> --model-dir <相同快照目录>` 补缺失样本；控制器拒绝活动 worker、变更的源码/权重/环境和重复样本，不重放已完成样本，恢复事件单独留痕。本次发现原始矩阵已完整完成，没有执行恢复控制器；该控制器的远端断点恢复尚未实测。
