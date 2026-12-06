# Linux / macOS 路线与阶段验收

新增实施分支见 [在线三层缓存](online-tiered-cache.md) 与 [P0–P6 实施门槛](tiered-implementation-plan.md)。下文的数据路径保留为同步分页基线，不代表新适配器已完成所有性能目标。

2026-12-06 按最新要求恢复 macOS 开发路线。Linux 继续验证开源框架上的异构 KV 管理，标准测试区为 RTX 5070 Laptop 8GB、WSL2 Ubuntu；结果必须标注虚拟存储边界，后续裸机结果另列。macOS 通过现有 MLX 框架继续验证和优化 KV 前缀复用、分支隔离及 RAM/SSD 缓存，两平台的专用接口与性能分别验收。仍只接入开源框架，不自建推理引擎。

常规 CI 检查 Linux Rust 网关、原生存储和 CPU 上的真实模型 Cache 契约，并恢复 macOS 网关自动回归；5070 承担 CUDA 与真实权重性能验收。MLX 缓存契约在 Apple Silicon 上单独验证，不将其等同于 Linux O_DIRECT/CUDA 验收。

2026-12-06 获准恢复远端工作，已通过现有 Windows SSH 入口连接 WSL，取回完整的 24 个 agent 分支样本与 12 个 SSD 读取消融样本，保留当时执行源码 SHA-256。历史结果见 [分支性能表](linux-branches-performance.md)，新增三层实现另跑独立矩阵。macOS 路线保留，远端与本地结果分别记录。

## 当前新增的数据路径

```mermaid
flowchart TD
    Model[Qwen3 / Llama 真实模型] --> API[Transformers Cache.update]
    API --> Append[追加当前层 KV 到尾页]
    Append --> Full{尾页已满?}
    Full -->|是| Slot[有界页槽分配 / 带代际编号]
    Slot --> Write[交换文件 pwrite / 可选 O_DIRECT]
    Write --> RAM[有界 CPU LRU]
    Full -->|否| Tail[保留当前尾页]
    RAM --> Gather[全注意力历史页读取与顺序还原]
    Tail --> Gather
    Gather --> GPU[当前层 KV 就位 GPU]
    GPU --> Attention[原模型注意力 / logits / 生成]
    Attention --> Release[序列结束后释放页槽和会话]
```

该路径按正确性和内存容量验证，尚未使用只读实验路径的 io_uring 和 Triton 页缓存。全注意力每层读取完整历史，存在明显搬运和 Python 调度开销，必须和原生 GPU/CPU offload 对照。

## 阶段与完成定义

| 阶段 | 本阶段验收 | 仍不能据此宣称的能力 |
| --- | --- | --- |
| 在线生命周期与模型接入 | 页写入/释放/复用、会话隔离、预算耗尽、错误处理；Qwen3/Llama 分块与增量 logits 一致；真实权重固定步数生成对照；vLLM 0.34.0 外部 SSD 历史前缀 tier | 完整 Qwen4、vLLM 活跃上下文换页与服务验收、生产级持久化 |
| 资源与吞吐权衡 | 原生 GPU、HF CPU offload、buffered/direct 交换的同输入独立进程 A/B；TTFT、每请求 token 间隔、吞吐和完整进程内存分开记录 | SSD 冷 NAND、裸机性能、长上下文扩展倍数 |
| QSA/混合状态 | 接入真实 indexer 选择，区分完整 KV、压缩/索引状态与 GDN 常驻状态；写回与读入共享身份、顺序和代际契约 | 仅凭几何或合成轨迹就完成架构适配 |
| 生产化与泛化 | 动态并发进出、故障注入/恢复、长跑、碎片/读放大、第二种真实模型和框架插件验证 | 仅凭单 GPU 小模型结果获得通用性结论 |

不预设一定加速。默认采用经实测有利的路径；降低 GPU 存储占用但增加延迟时必须公开权衡。每阶段只在代码、原始结果和复现命令齐备后标记验收。
