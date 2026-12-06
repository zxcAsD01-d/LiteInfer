# Linux KV 存储实验模块

这是 Linux 主线实验模块，使用 PyTorch/CUDA 验证 KV 分块、热度策略和数据搬运。
主分支新增 Qwen3/Llama 显式 Transformers Cache 接口，支持在线追加和释放；尚未接入
LiteInfer HTTP 服务、vLLM 或 Qwen4 混合架构。macOS/MLX 路线恢复，能力与性能单独验收。

真实权重推理、分页分配器和资源测量见[真实推理接入](../../docs/linux-inference.md)。
公开 Cache 接口上的 fork/回滚共享、在线 SSD 合并读取和逐项赛题验收见[框架 KV 管理](../../docs/linux-framework-kv.md)。
新增 `TieredCache` 实验路径支持 GPU 热页、pinned CPU 温页、预算压力下的后台 SSD 写回、
有界预取及同族分支共享，详见[在线三层缓存](../../docs/online-tiered-cache.md)。
它仍是显式 Cache 适配器；性能门槛与服务集成分别验收。
后续批量访问、页表复用和尾页/gather 融合的边界见[热路径设计](../../docs/tiered-hotpath-design.md)，
旧/新交错的完整进程结果见[热路径性能表](../../docs/linux-tiered-hotpath-performance.md)。
真实目标模型的 indexer/GDN/PLE 状态域见[Qwen4 配置与状态审查](../../docs/qwen4-state-audit.md)，
配置审查不代表该模型已经接入。
本页下面的 QSA 结果仍是合成轨迹微基准，两类结果分开报告。

基准使用 Qwen4 官方配置的单个 QSA 层几何形状，BF16 K/V，固定随机种子。
访问轨迹是合成的，不能替代实际 QSA indexer 输出或端到端模型性能。

```sh
# 在独立环境准备匹配 GPU 的 CUDA PyTorch；安装可选 Triton：
python -m pip install -e 'backends/linux[fused]'
python scripts/build_linux_native.py
PYTHONPATH=backends/linux python -m unittest discover -s backends/linux/tests -v
python scripts/benchmark_linux_kv.py \
  --model-config /path/to/Qwen4-config.json \
  --output benchmarks/linux-5070-local.json
```

需要支持当前 GPU 架构的 PyTorch CUDA 运行时和 NumPy。报告记录版本、GPU、配置摘要、
代码 SHA-256、原始样本、CUDA 同步后的墙钟时间，以及实验范围。
基础 C 模块需要 Linux、C11 编译器；不需要 root，也不修改内核或全局页缓存。

- 内存：预分配 pageable/pinned H2D、D2H；分配与 pinning 不计入搬运计时。
- 文件：暖 OS 页缓存的 readinto/mmap → CPU staging → GPU；不声称是冷 SSD 延迟。
- QSA：随机索引打包、地址排序后恢复顺序、完整冒泡排序对照；逐值验证不丢块。
- 热度：相同预算下比较 LRU、累计 LFU、每次访问最多 8/64 次相邻交换的冒泡策略。
- GPU 页缓存：实际执行 CPU 打包、H2D、GPU gather 和缓存安装，逐步校验；不执行注意力。
- 融合路径：有界批次 LRU 和一个 Triton gather/安装内核，保护本批次所有命中槽位。
- SSD：不可变全键哈希索引、按字节预算的 CPU LRU、地址合并 `preadv`，可显式启用 `O_DIRECT`。
- 三层就位：`TieredKvPager` 将 SSD、CPU LRU、GPU LRU 串联；文件组和 GPU 输出逐值一致。
- 并发切换：两个 pinned 缓冲、独立 CUDA copy stream、事件依赖和单工作线程预取；使用真实 SDPA。

热点轨迹为 80% 请求组来自热点集合，运行中途换热点；另有均匀访问对照。
累计 LFU/冒泡版本尚未加入时间衰减，元数据也未设置长期服务预算。它们是待测策略，
不是推荐的生产默认值。不同策略按轮转顺序交错执行，预热样本不计入分位数。

## 可选 io_uring 与复现

需要 Linux 6.0+、liburing 2.3+（实测 2.5），并允许 io_uring 系统调用。基础 `preadv`
不需要 liburing。Ubuntu 24.04 可通过系统包安装 `liburing-dev`；也可解包到自有目录，
将 `--liburing-prefix` 指向包含 `include/` 和 `lib/**/liburing.a` 的前缀：

```sh
python scripts/build_linux_native.py --liburing-prefix /usr
PYTHONPATH=backends/linux python -m unittest discover -s backends/linux/tests -v
python scripts/benchmark_linux_storage.py \
  --output benchmarks/linux-storage-local.json --trials 7 --seed 20261205
```

io_uring 使用队列深度 32 的 READV，不启用 SQPOLL，不声称使用注册缓冲或 GPUDirect。
请求错误会回收所有完成事件；提交/等待错误触发同步取消，失效实例拒绝继续读取。
`O_DIRECT` 不支持或缓冲未对齐会明确报错，不静默退回页缓存。

`NativeStore` 只读既有固定组文件，调用者负责持久保存全键清单及模型/租户命名空间。
全键相等才命中；哈希不是内容校验、身份认证或安全隔离。一个实例的 CPU LRU 使用互斥锁；
并行来自内核 I/O 队列和 CPU/GPU 流水线，不代表任意数量 Python 线程并行修改缓存。
`TieredKvPager.fetch` 接收清单中的稠密序号、保持原选择顺序；返回缓冲借用到下次 fetch。
每个 pager 仅供一个主机调用者使用，调用者须等待 CUDA 完成后释放实例；异常后新建实例。

## 性能边界

基准中同一次运行交错对比，相同种子/请求/预算；三组种子的原始样本和完整性能表见
[Linux 性能报告](../../docs/linux-performance.md)。暖文件读取和 `O_DIRECT` 分开报告；
WSL2 中后者仅绕过来宾页缓存，不能作为裸机冷 SSD/NAND 性能。
流水线提前知道下一请求，SDPA 重复 10 次；不执行权重投影、GDN、索引器或完整模型。
这是合成的多会话切换，不能转换成完整推理的 token/s。

只读 `NativeStore` 路径仍缺少在线写回；新增 `LivePageStore` 单独提供临时交换文件的
在线追加、固定页分配与回收，不能与只读原生索引混为同一实现。仍缺少崩溃恢复、
GDN/索引器/N-gram 完整状态、生产碎片分配器、
真实 indexer 轨迹与准确率验收、vLLM/Transformers 透明接入、多 GPU/AMD 验证。
实验缓存保持显式启用；不将微基准优化自动替换为生产默认。
