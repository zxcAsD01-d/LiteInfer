# Linux 在线 KV 与真实推理接入

本页描述 v1.1.0 之后主分支的新实验，历史 v1.1.0 发行包不包含本接口。开发重点为 Linux；macOS/MLX 维持兼容。

## 显式接入

在具有 CUDA PyTorch 的独立 Linux 环境安装 `python -m pip install -e 'backends/linux[hf]'`。当前验证 Transformers 5.23.0、PyTorch 2.14.1；CPU CI 使用同版本的 PyTorch CPU wheel。

```python
from pathlib import Path
import torch
from liteinfer_linux.hf_cache import PagedCache

# model 为已加载到 CUDA 的 Qwen3 或 Llama，inputs 为同设备的输入。
with PagedCache(model.config, Path("work/kv"), disk_bytes=1024 * 2**20,
                cpu_bytes=16 * 2**20, page_tokens=64, max_tokens=8192,
                dtype=model.dtype, direct=True) as cache:
    with torch.inference_mode():
        output = model.generate(**inputs, past_key_values=cache,
                                max_new_tokens=32, do_sample=False)
```

通过公开 Cache 参数接入，不修改 Transformers 源文件。当前仅支持 Qwen3/Llama 的固定 batch 完整注意力、greedy 生成；不支持训练、beam/batch 重排、滑窗、QSA、GDN 混合状态、speculative crop、torch.compile 或复用已失败的会话。完整混合架构会在初始化时明确拒绝。HTTP 服务尚未接入此路径。

## 在线分配与错误语义

- 满尾页写入私有临时交换文件；空闲槽复用，代际编号和 store 身份阻止失效引用及其他会话误命中。物理页数和 CPU LRU payload 都有上限。
- 页使用 SHA-256 验证磁盘读入；短读写会继续完成，零进展、截断、校验失败、磁盘错误和预算耗尽明确抛错。Cache 失败后拒绝后续 update，可显式 reset 清理，或关闭并新建会话。
- `reset/close` 释放序列页。交换文件仅服务本进程，不持久保存索引，不承诺进程崩溃恢复、跨进程前缀重用或安全认证；不把 O_DIRECT 当作 fsync。
- `direct=True` 显式启用 O_DIRECT，尾页/读缓冲按 4096 对齐。文件系统不支持或 I/O 失败时上报，不静默降级。buffered 路径另作对照。WSL2 仍可能命中宿主/设备缓存。

## 预算与计时边界

CPU LRU 预算仅计缓存页 payload。各层尾页与 scratch、元数据、当前层 CPU/pinned 历史拼接、CUDA 当前层张量及运行时资源另计，不能将 16MiB LRU 宣传为进程内存限额。GPU 仍需容纳权重、当前层历史和注意力工作区。定长槽消除了槽内动态分配，但尾页空闲和对齐 padding 仍有浪费，尚不是异构尺寸生产分配器。

`max_tokens` 与磁盘页预算分别是上限，任一耗尽都会报错；必须按模型层数、KV 头数、维度和 batch 计算实际页需求。

真实基准使用预训练权重、固定公开提示的 token 序列、分块预填充、固定长度 greedy 解码以及 1/4 会话轮转。每种模式每轮独立进程，轮转运行顺序；模型加载与分词不计时，Cache 构造计入。

TTFT 从所有会话同时到达到各自首 token，包括轮转等待；token 间隔按每个会话记录，另列 GPU 服务步骤耗时。输出吞吐包含预填充，decode 吞吐仅计后续解码，两者分开。VmHWM 包含模型加载峰值；RSS/PSS 为测量边界快照；PyTorch allocated/reserved 不是驱动总显存。

## 复现

先在自己的缓存目录下载固定 revision 的模型权重。权重不进入仓库，也不自动执行远程模型代码。

```sh
PYTHONPATH=backends/linux python -m unittest discover -s backends/linux/tests -v
python scripts/benchmark_linux_inference.py \
  --model-dir /path/to/local/Qwen3-0.6B-snapshot \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --output benchmarks/linux-inference-qwen3-5070-local.json \
  --contexts 512 2048 --sessions 1 4 --trials 3 --new-tokens 16
```

脚本先用真实权重验证跨页、分块及增量 logits，然后逐模式核对生成 token ID。原始结果记录模型文件和执行源码摘要、每轮样本、TTFT、token 间隔、CPU 时间及内存。此测试不替代任务准确率、长上下文质量或开放负载分布评估。

另用 `scripts/validate_linux_inference.py --model-dir /path/to/snapshot --revision c1899de289a04d12100db370d81485cdf75e47ca --output benchmarks/direct-validation.json` 强制 CPU LRU=0，验证真正文件重读的完整 logits。已测结果与限制见 [性能表](linux-inference-performance.md)。
