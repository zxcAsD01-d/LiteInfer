# 在线三层 KV 缓存：实现与验收边界

这是 `TieredCache` 的显式 Transformers Cache 适配器，处于实验阶段。Linux 是 CUDA/SSD 正式测试区；macOS/MLX 原有路线保留，不把此适配器称作 MPS 后端。旧 `PagedCache`、`BranchingCache` 与历史基准继续保留。

## 实际数据路径

```mermaid
flowchart TD
    A[Transformers Cache.update] --> B[私有 GPU 尾页]
    B --> C[不可变满页 / 同族引用共享]
    C --> G[有界 GPU 热页池]
    G -->|水位压力 / CUDA fence| R[有界 pinned CPU 温页池]
    R -->|预算压力 / 合并写回| W[有界后台 POSIX I/O 队列]
    W --> D[带代际编号的 SSD 槽位]
    D --> P[按已知层顺序预取 / 校验 SHA256]
    P --> T[有界 pinned I/O 池]
    T --> H[H2D 与 GPU staging]
    G --> K[Triton gather 到当前层连续 workspace]
    H --> K
    K --> F[原框架 attention 与生成]
    C --> S[fork / checkpoint / rollback]
```

满页首先保留在 GPU，只有降级到 CPU 且 CPU 达到预算压力时才建立 SSD 后备。CPU-only 正确性测试从 CPU 温页开始。显式 `store.flush()` 可强制建立后备；普通生成不调用它。读到的页可进入空闲 CPU 槽位，复用收益较高的页可重新进入 GPU；当前 gather 的热页受到保护。策略可选择 LRU 或访问频次衰减、最近访问及共享引用共同决定的确定性复用收益。没有使用未来 token 或未来 QSA 选择作为预取提示。

GPU 淘汰优先级由有界堆维护。复用策略要求候选收益超过受害页 1.5 倍才替换，避免密集扫描时反复搬运。热度半衰窗口按块访问计数，适配器取 `heat_half_life`（默认 8192）与模型最大 KV 页工作集的八倍两者较大值；有效值写入统计，不能把每块访问误当成一个解码步。

新原生写接口 `li_transfer` 将相邻文件偏移合并为 `preadv/pwritev`，处理 EINTR、短读写与错误。Python 的有界后台执行器在调用期间保留缓冲区引用，并提供提交、轮询及取消接口。取消只能取消尚未执行的任务；已执行任务必须等完成后释放。**这条在线路径不是 io_uring**；旧只读实验的 io_uring 能力不计入在线路径验收。
取消结果被消费后，其执行器任务仍占用物理队列槽，直到后台线程实际取走；反复取消不能绕过队列深度。需求读在 staging 被占用时持续等待真正可用的槽位，不把无关写操作完成误当作读取就绪。

## 使用方式

```bash
python -m pip install -e 'backends/linux[hf,fused]'
python scripts/build_linux_native.py
```

```python
from pathlib import Path
from liteinfer_linux.cache_config import CacheScope, TieredCacheConfig
from liteinfer_linux.tiered_cache import TieredCache

limits = TieredCacheConfig(
    directory=Path("work/online-swap"),
    gpu_bytes=128 * 2**20, cpu_bytes=128 * 2**20,
    disk_bytes=1024 * 2**20, io_bytes=8 * 2**20,
    workspace_bytes=128 * 2**20, checkpoint_bytes=64 * 2**20,
    max_tokens=8192, io_backend="native",
    native_library=Path("work/native/libliteinfer_store.so"),
)
scope = CacheScope(model_revision="the-exact-model-commit", tenant="tenant-a")
with TieredCache(model.config, limits, scope, dtype=model.dtype) as cache:
    output = model.generate(input_ids, past_key_values=cache, max_new_tokens=32)
```

模型和输入必须已经位于配置的 CUDA 设备，调用必须在 `torch.inference_mode()` 或 `torch.no_grad()` 下执行。当前验证 Transformers 5.23.0 的 full-attention Qwen3/Llama、固定 batch。CUDA gather 需要 Triton；没有更改安装的框架源文件。

在完整 forward 边界调用 `checkpoint(name)`、`rollback(name)`、`fork(checkpoint=None)`；`crop(-n)` 按 Transformers 5.23 语义删除 n 个 token。父会话关闭后子会话仍有效。尾页私有，满页共享；同族所有分支共同使用 GPU/CPU/SSD、I/O、workspace 和 checkpoint 总预算。不同实例不自动匹配前缀。

## 身份、状态和内存口径

- 作用域包含精确模型 revision、租户、adapter、RoPE 和状态类型。逻辑块另含分支 lineage、层、token 区间、dtype 与形状。哈希索引仍核对完整身份，不把哈希碰撞当命中。变更模型或配置应新建作用域及会话；调用方提供准确 revision/RoPE 标识。
- 逻辑引用和物理 SSD 槽分别使用代际编号。最后一个引用释放时，有未完成 I/O 的页进入隔离状态，完成后才能回收。CUDA 使用事件保护 GPU 和主机 DMA 源。
- GPU 页池、pinned CPU 池、pinned I/O 池均固定容量；对齐开销计入主机池预算。`workspace_bytes` 另计尾页、每会话连续 attention 输出、pinned 打包与 GPU staging、CPU/GPU 页表。冷页先在有界 pinned 区打包，再批量 H2D；主机区复用前等待上次 DMA 完成。快照尾页受全族 `checkpoint_bytes` 限制。
- Python 哈希索引以 `max_pages` 限制基数，报告 `metadata_shallow_bytes`，**不把浅层计量或 payload 预算称作进程 RSS 硬上限**。Python、CUDA allocator、框架权重及操作系统页缓存另有开销；基准同时记录 RSS/PSS/HWM 与 CUDA peak。
- 每会话只有一个 caller 和 CUDA stream。attention 返回值借用当前会话 workspace，在下一层 update 时可被覆盖；只支持推理。子会话有独立 workspace，完整页仍共享。不能把这个适配器当作框架原生的零拷贝 PagedAttention。
- 原生后端显式选择失败会报错；`auto` 的回退原因写入统计。O_DIRECT 不静默回退。后台错误在 poll、后续访问或 close 时传播。交换文件临时且不支持进程崩溃恢复。

## 可复现验证

```bash
# 全部 Linux 回归；正式 CUDA 主机禁止以 skip 代替通过。
python scripts/validate_linux_tiered.py --require-cuda --cycles 200000 \
  --output benchmarks/linux-tiered-regression-5070-20261206.json

# 所有模式每组五个独立进程，轮换顺序；模型必须已离线下载且固定 revision。
python scripts/benchmark_linux_tiered.py \
  --model-dir /absolute/path/to/pinned/snapshot --revision EXACT_COMMIT \
  --contexts 2048 --trials 5 --scenarios decode \
  --output benchmarks/linux-tiered-decode-5070-20261206.json

python scripts/benchmark_linux_tiered.py \
  --model-dir /absolute/path/to/pinned/snapshot --revision EXACT_COMMIT \
  --contexts 2048 --trials 5 --scenarios branches \
  --modes dynamic_gpu paged tiered_hot tiered_constrained tiered_direct \
  --output benchmarks/linux-tiered-branches-5070-20261206.json
```

正式计时包含 cache 建立、场景执行及已提交 I/O 的 drain；不含模型加载、单独的逐位验证、预热、输出哈希及 cleanup。decode 吞吐与完整分支场景耗时分开报告。独立验证使用 63/3/65/1/1 token 分块，比较每次 forward 最后一个 token 的完整词表 logits，不是所有位置的 logits；正式 decode 比较全部生成 token ID，正式分支比较各次 forward 最后 token 的词表 logits 摘要。失败和输出不一致写入报告并使矩阵失败。原始结果记录执行源码、模型配置/权重与原生库 SHA256。

`profile_linux_tiered.py` 另外输出 CUDA/CPU trace；trace 样本不混入正式性能统计。WSL2 guest O_DIRECT 只能说明绕过 guest page cache，不能证明裸机 SSD 或冷 NAND 性能。

完整表格见 [在线三层性能表](linux-tiered-performance.md)。表中保留初版负结果，并提供恢复旧源码的补丁；未完成和失败的调试试跑不混入五轮统计。
后续热路径改动、预算和边界见[设计说明](tiered-hotpath-design.md)，另用
[85 个交错独立进程](linux-tiered-hotpath-performance.md)复测，不覆盖首轮原始结果。

## 后续门槛

详见 [实施阶段](tiered-implementation-plan.md)。在线可写 io_uring、无阻塞 GPU 迁移队列、vLLM 外部 connector、真实 QSA/混合递归状态适配、第二种硬件及八小时服务长跑仍需独立实现或验收，不能用此版本的 full-attention 单机测试代替。
