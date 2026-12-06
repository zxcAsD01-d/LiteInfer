# vLLM 外部 SSD 历史前缀缓存

通过 vLLM 0.34.0 的 SecondaryTierManager 和 module_path 工厂加载，不修改框架源码。GPU attention、前缀哈希、CPU 传输缓冲区及调度仍由 vLLM 负责。缓存用于同一引擎内独立请求的历史 KV 查找及恢复。

该路径不能把单条活跃序列的 attention KV 任意换出 SSD；超过 GPU attention 容量时，引擎仍可能拒绝启动。活跃上下文分层由 Transformers TieredCache 单独验收。

## 安装与配置

单独创建 vLLM 环境，不与 HF 可选依赖混装：

    python3.12 -m venv .venv-vllm
    .venv-vllm/bin/pip install -e 'backends/linux[vllm]'
    .venv-vllm/bin/python scripts/build_linux_native.py

在原有引擎配置中加入：

    from pathlib import Path
    from vllm import LLM
    from liteinfer_linux.vllm_config import VllmSSDOffload

    offload = VllmSSDOffload(
        cpu_bytes=512 * 2**20,
        directory=Path("work/kv-ssd"),
        disk_bytes=2 * 2**30,
        native_library=Path("work/native/libliteinfer_store.so"),
        direct=True,
    )
    engine = LLM(model="/path/to/local/model", kv_transfer_config=offload.to_vllm())

也可将 offload.as_dict() 的 JSON 传给 vLLM CLI 的 --kv-transfer-config。示例的 CPU/SSD 容量仅为缓存层预算，不包括其他进程内存。整引擎显存包含权重、KV、工作区及驱动分配，需独立测量。

未指定 native library 时使用 POSIX 后端；显式指定后加载失败会报错。direct=True 要求文件系统及缓冲区/块满足 O_DIRECT 对齐条件，I/O 错误会报告失败，由框架重算，没有静默 buffered 回退。默认 direct=False，评测需记录实际模式。

## C 校验路径

原生传输新增 li_transfer_checked，将 preadv/pwritev 与 IEEE CRC32 合并到同一次释放 GIL 的 C 调用。
构建脚本默认优先使用系统 libdeflate 运行库（Ubuntu 包 libdeflate0），没有时构建 zlib 版本。
两者使用同一个 IEEE CRC32 多项式，继续校验每个 KV 块；不替换成不兼容的 CRC32C。
构建需要 C 编译器与 zlib 开发头（Ubuntu 包 build-essential、zlib1g-dev）；libdeflate0 为可选运行库。

    python scripts/build_linux_native.py --crc-provider auto
    python scripts/build_linux_native.py --crc-provider zlib --output work/native/libliteinfer_zlib.so

完整原生回归还需 liburing 开发文件；已有依赖时用 --liburing-prefix PREFIX，PREFIX 内应有 include/ 和 lib/liburing.a 或 lib/*/liburing.a。
未编入 liburing 时，相关能力测试会跳过，不能算作零跳过的完整验收。

checksum_backend 默认为 auto：仅在 native 库使用 libdeflate 时自动开启 C 校验；普通 zlib 保留旧 Python 调用路径。
可显式选 python/native 做消融。指定 native 而原生符号缺失会报错；auto 兼容旧版库。
cache.stats() 返回实际 checksum_backend、checksum_provider 和排队/I/O/CRC/绑定阶段的累计纳秒。
worker 累计时间不能当作请求延迟；Python 侧计时包含恢复 GIL 等待，C 计时不包含该等待。

流程：框架租借 CPU 块 → 有界队列 → C I/O＋CRC32 → 完成队列 → 校验通过后交还框架。
该改动没有新增内核模块、GDS 或在线可写 io_uring，框架源码保持原样。
真实推理与存储消融见 [C 校验性能表](linux-c-crc-performance.md)，不能用存储微基准替代端到端结论。
WSL2 的公开 pinned-memory 开关在本机所有 offload 对照中均触发 CUDA illegal memory access；不建议开启。
基准驱动默认保留环境设置，可用 --no-vllm-wsl-pin-memory 显式关闭并记录实际状态。

## 生命周期与边界

- 内存索引包含前缀键、槽位、代际、LRU 与 CRC32。文件大小向下取整为完整块，逻辑容量不超过配置；稀疏文件不代表物理空间已预留，磁盘耗尽明确报错。
- 成功保存返回 HIT，正在写返回 RETRY，其余返回 MISS。命中是索引判断；读完成并通过校验后，才向框架报告恢复成功。
- 传输中的槽位不可淘汰。目标 CPU 缓冲区只在 I/O 不再接触后释放；错误不会导致后台仍写入的缓冲区被提前复用。
- 默认 CRC32 检测偶发损坏，不是安全哈希。校验在 I/O 线程执行，有 CPU 和内存带宽成本。
- 完成队列与提交队列均有界。队列满、槽位全被锁定或批次超过容量时，适配器记录警告并返回失败；已提交 I/O 异常记录错误，并失效相关索引。
- 有界 I/O worker 池调用已有 native preadv/pwritev；相邻槽位可合并。外部 SSD tier 默认四个 worker，HF 原路径仍默认单 worker。尚无读取抢占、多队列公平调度、GPU 直达存储或新内核模块。

临时文件在引擎关闭时删除；仅支持进程内跨请求历史命中。没有跨重启恢复、多引擎共享文件或持久索引，不能称为数天保留能力。后续持久化需要模型/布局/租户命名空间、提交日志及恢复一致性。

## 验证

    PYTHONPATH=backends/linux .venv-vllm/bin/python -m unittest discover -s backends/linux/tests_vllm -v
    .venv-vllm/bin/python scripts/benchmark_prefix_ssd.py --output work/prefix-ssd.json

存储微基准对照同版本 vLLM 原生 FS 批量函数，使用相同对齐缓冲区、块大小及 direct 设置，包含完整输出 CRC32 校验。同步文件元数据查询微基准不等同 vLLM 原生异步 lookup 调度。

真实引擎通过 benchmark_linux_budget.py 的 vllm/vllm_offload/vllm_fs/vllm_ssd 模式和 history-churn 参数对照。分别测完整重访、回滚前缀、共享前缀后分叉，记录分层命中指标与输出。未看到 disk 层命中时，不能将 TTFT 改善归因于 SSD。

显存测试包含启动阶段。仅设置 gpu_memory_utilization 或 GPU KV 池大小不等于整引擎硬上限；2GiB 不达标的样本不能用于宣称该预算下的收益。历史卸载另可显式固定 vLLM GPU KV 池，并为所有对照使用相同总预算、CPU 容量、请求和淘汰压力。

本轮同时保留默认 FlashInfer 工作区和显式 --vllm-workspace-mib 64 的独立分组。参数在导入 vLLM 前设置公开环境变量，并记录实际配置；工作区大小不是实测占用，是否满足整引擎预算仍看采样。所有 vLLM 对照模式使用相同调优，不将配置变化算作 SSD 插件的独立收益。64MiB 不是所有模型的推荐值，不能外推 QSA 大模型。

原生 FS 对照没有与 LiteInfer 等价的容量淘汰上限。当前短负载用于接口和请求延迟比较，不能证明等容量长期保留优势。合成文本、8 token 输出和三轮样本也不代表生产 agent 工作分布或尾延迟。
真实引擎的原生 FS 配置为 4 个读线程及 4 个写线程；LiteInfer 为 4 个共享 I/O worker，均保留各自实现的调度。存储微基准使用等深度 worker、分开的读写阶段，不能与真实引擎线程拓扑混同。

WSL 退出后的显存回落可能延迟。测试器等待连续空闲采样；已有可信空闲值时用 --idle-baseline-mib 指定，避免将上一进程残留算到下一进程。仍未回到基线的样本会标为不稳定或 device_busy。旧样本的基线不稳定不能解释为确定的显存超额。

ManagedPageStore 在 SSD 逻辑容量满时，只回收已有 RAM/GPU 有效副本、无在途传输的 SSD backing。批内待写页不可回收，槽位复用更新代际；没有替代副本时明确报告容量不足。flush 要求 SSD 能容纳所有活页，不能将部分 backing 冒充完整快照。

回归及结果摘要分别生成：

    PYTHONPATH=backends/linux .venv-vllm/bin/python scripts/validate_linux_vllm.py --output work/vllm-contract.json
    python3 scripts/report_linux_budget.py

报告器核对矩阵覆盖、源码归档、模型及 native 库摘要，以及回归零失败、零跳过。JSON 的 complete 表示实验收集完毕，失败、超额和容量拒绝仍保留，不表示所有验收目标通过。

DeepInfer + 3FS 的限制见[验收计划](vllm-budget-plan.md)。锁定版本尚未完整开源生产 KV 管理器，目前没有“超越 DeepInfer + 3FS”的实测结论。
