# 变更记录

## 未发布 · 开源框架 KV 管理

- 新增 C 批量 I/O＋IEEE CRC32 融合路径，优先使用系统 libdeflate；保留 Python/zlib 消融、损坏检测、有界队列和旧库兼容。普通 zlib 的 C 融合未通过真实推理回归门槛，不默认启用；见 [C 校验性能表](docs/linux-c-crc-performance.md)。
- 继续 Linux 异构 KV 存储与真实推理接入，恢复 macOS/MLX 缓存优化路线和 macOS 网关常规 CI；平台相关能力与性能分别验收。
- 新增有界临时 KV 交换页、代际槽位回收、独立会话身份、CPU LRU、完整页校验和、短读写处理及显式 O_DIRECT。
- 新增 Qwen3/Llama 的显式 Transformers Cache 接口，支持分块预填充、在线追加、greedy 生成和会话清理；不支持混合/稀疏/滑窗层和 beam search。
- 新增真实权重、多会话轮转、独立进程 A/B 和 CPU/RSS/PSS/GPU 内存测量；不默认启用交换缓存，不将内存节省表述为吞吐提升。
- 新增 Transformers `BranchingCache`：完整页引用共享、私有尾页、显式 fork/checkpoint/rollback 和负数 crop；记录页读取频次/最近访问，限制分支与快照预算，代际隔离废弃分支。
- 同步分页路径新增连续槽位合并读取与逐页校验，保留逐页消融；真实权重下对照 GPU 复制、分页重放及共享分支，不将这些历史结果称为自动前缀哈希、GPU 热页动态迁移或 vLLM 接入完成。
- 新增独立 `TieredCache`：有界 GPU 热页、pinned CPU 温页与 SSD 冷页，衰减热度/共享价值准入、按层预取、后台原生 `preadv/pwritev` 批量读写和 Triton 页 gather；同族 fork/快照/回滚共享满页。该在线路径仍有同步 GPU 降级等待，尚未使用可写 io_uring。
- 新增页与 SSD 槽位双代际、I/O/DMA 生命周期保护、错误传播及取消任务的物理队列上限；预算分开覆盖 payload、工作区和 checkpoint，Python 索引只作基数约束和浅层计量。
- 新增完整 forward 边界的 GPU 物理页池缩放、按需工作区与会话停放；SSD 满时仅回收有其他有效副本且无在途 I/O 的 backing，不丢弃最后有效副本。
- 新增 vLLM 0.34.0 外部 SSD tier：复用原生块所有权与前缀哈希，使用有界常驻索引、LRU、CRC32、槽位代际及批量后台 I/O；不修改框架源码。历史仅在同一引擎内保留，尚无跨重启恢复或多引擎共享。
- 新增[整引擎 2GiB、动态预算与历史 KV 实测](docs/linux-budget-ssd-performance.md)，保留失败、超时、超额及容量拒绝；分别对照原生 vLLM、CPU offload、原生 FS 与外部 SSD。没有超越 DeepInfer KV + 3FS 的实测结论。
- 保存 5070 上五轮独立进程矩阵、完整输出一致性、百万生命周期操作和独立 CUDA trace；[性能表](docs/linux-tiered-performance.md)保留负结果与旧版恢复补丁。性能门槛、vLLM 活跃序列换页与服务、真实 QSA 及长跑另行验收，实验不自动替换默认后端。

## 1.1.0 · 2026-12-05

- 新增 Linux x86_64 网关发行包、外部后端配置、systemd 部署与 Linux/macOS 自动检查。
- 新增独立 Linux KV 实验模块：固定组页缓存、pinned 搬运、Triton 融合 gather/安装、常驻全键哈希索引与有界 CPU LRU。
- 验证 SSD 文件 `preadv` 合并读取、`O_DIRECT`、双缓冲 H2D/SDPA 流水线与多会话切换，保存原始数据及性能表。
- 基准采用 Qwen4-35B-A3B 配置的单 QSA 层几何和合成访问轨迹；不宣称完整模型、vLLM 透明集成、真实冷 NAND 或 token/s 加速。
- 保留完整冒泡排序和原 Python 页缓存的负结果；实验优化不默认替换现有推理后端。

## 1.0.0 · 2026-11-21

- 新增 Apple Silicon macOS 安装包与 SHA-256 校验文件。
- 控制台提供流式出字速度、窗口输出吞吐、P95 首段延迟、请求缓存命中和输入 token 复用率。
- 系统快照提供内存压力、可读传感器温度和电池放电功率。
- 受管 MLX 提供 RAM/SSD 前缀缓存、索引分析、延迟分位数和缓存管理；SSD 默认关闭。
- 原有 SQLite 元数据自动迁移，历史记录缺失的监控字段保持为空。

## 0.3.0 · 2026-11-20

- 新增显式开启的 Qwen3.5 small-M Metal 实验路径，支持混合 4/8-bit affine 权重，按矩阵形状选择 M=6–8 内核；单请求及不支持的形状继续使用原生 MLX 算子。
- M1 Pro、128 输入/64 输出、每组 2 次预热和 5 轮交错 A/B：单发 151.3、6 发合计 302.0、8 发合计 442.8 解码 token/s；8 发原生基线为 301.3，提升约 46.9%。整段吞吐单发 127.4、8 发合计 298.7 token/s，不包含加载、分词和 HTTP。
- 保存逐轮吞吐、输出差异、带宽模型和失败的投影融合实验，并提供可复现脚本。单发为原生回退，不将短测差异计为实质优化。
- small-M 默认关闭，batch 6/8 仍有 greedy 输出差异；质量验收及单发 300 / 8 发 1600 token/s 的原目标均未完成，不宣称推理准确率提升。
- Rust、网页标题与可选 MLX 包版本统一为 0.3.0，保留主分支现有 Apache-2.0 许可及上游 MIT 代码声明。

## 0.2.0 · 2026-11-18

- 统一 LiteInfer Rust API 与网页控制台发布版本为 0.2.0，首次安装默认使用 Qwen3.5‑0.8B OptiQ q4，API 别名统一为 `qwen3.5-0.8b`。
- MLX 后端继续使用 MLX-LM 原生推理、连续批处理与前缀缓存；明确区分原生批量基准、HTTP 吞吐和独立实验性 MLX 组件。
- 在 Apple M1 Pro 上以 128 prompt / 64 generation、3 次试验复测，batch 6 平均解码吞吐约 276 token/s；附可复现参数和单请求/批量吞吐边界。
- 保留 Valen Decisions API 与既有通用模型、OpenAI/Anthropic 兼容能力。

- 网页配置向导、浏览器本地 JSON 校验与预览；首次启动自动生成配置和临时管理密钥。
- HuggingFace / ModelScope / 本地目录下载，支持 revision、自定义镜像根地址与环境令牌引用。
- 内嵌 MLX 生命周期插件：独立环境安装、safetensors/架构/模板/前向校验、量化转换、本机启动、自动注册与重启恢复。
- 运行时模型注册表支持持久化外部后端；保留并公开模型原生上下文配置。

- 支持自定义 N 并发和非负排队容量，移除 128/4096 产品限制，增加溢出与运行时上限校验。
- 入口容量、流式背压块数、元数据队列容量均可配置，默认保持兼容。
- 公开可选 MLX 优化源码、连续批处理引擎、批处理 CLI、真实权重基准脚本与中文接入文档。
- 包含编译稀疏采样、请求独立 PRNG、租户/模型隔离前缀 KV LRU、自适应预填充、重复预填充合并与可选 Llama 投影融合。
- 新增多 N 调度/HTTP 压测、MLX 缓存/采样/数值一致性测试，修复嵌套私有文件的发布扫描遗漏。

## 0.1.0 · 2026-11-16

- Rust API核心、可配置模型注册与共享HTTP连接池。
- OpenAI Chat/Completions与Anthropic Messages的JSON/SSE支持。
- 默认3并发、有界FIFO队列、连接预算、总超时和取消回收。
- 工具增量JSON、UTF-8安全SSE解析和背压管线。
- Key哈希存储、创建/撤销、中文控制台与元数据监控。
- 中文文档、macOS launchd示例、待启用的CI与发布模板、脱敏扫描与可复现压测脚本。
