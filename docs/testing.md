# 测试与压测

服务压测报告只保存状态码、延迟、吞吐、token 总数和资源计数，不保存用户请求正文、Key 或私有模型输出。独立的公开固定夹具基准可保存生成 token ID 或完整 logits 摘要以核对无损一致性，不包含用户会话。模拟后端的 token 是固定夹具，不能作为模型速度结论；真实模型报告注明后端配置和测试范围。

## 自动检查

```sh
cargo fmt --all -- --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --all-targets --locked
cargo build --release --locked
node tests/frontend/model-config.cjs
python3 -m unittest discover -s plugins/mlx/tests -v
python3 scripts/privacy_check.py
```

单元与集成测试覆盖：

- 配置、URL、并发和请求大小边界；
- Key 哈希、撤销、权限分离和数据库 0600；
- SSE 的 UTF-8 分块、CRLF、超限和异常结束；
- OpenAI JSON/SSE、Completions、工具调用和真实 usage；
- Anthropic JSON/SSE、文本块、工具参数增量、tool_result、错误和官方 SDK 版本头；
- 取消回收、队列满、1/2/3/8/32/256/1024 活跃并发峰值、元数据脱敏和控制台 CSP。

## 可复现压测

Linux 与 macOS 网关均运行常规 CI，平台专用的 KV 测试单独验收。Linux 框架 Cache 测试使用独立环境中的 CUDA PyTorch，加装 `python -m pip install -e 'backends/linux[hf,fused]'` 后执行：

```sh
python scripts/build_linux_native.py
PYTHONPATH=backends/linux python -m unittest discover -s backends/linux/tests -v
python scripts/report_linux_inference.py
python scripts/report_linux_branches.py
```

CPU CI 单独执行页存储、共享、Qwen3/Llama 小随机模型 Cache 契约，不下载模型；CUDA、Triton 与真实预训练权重由 5070 测试区补齐。必须区分跳过和通过，不能将缺依赖的 skip 计入 CUDA 验收。真实框架路径的赛题完成状态见 [逐项验收](linux-framework-kv.md)，[普通推理性能表](linux-inference-performance.md)与[agent 分支性能表](linux-branches-performance.md)分别报告。两份完整原始数据已取回，CI 只复现表格并校验数据，不在托管 runner 上重复 GPU 性能基准。

2026-12-06 在 5070 标准区重新执行 Linux 全套 48 项测试，全部通过、0 跳过，包含 CUDA/Triton、原生存储、O_DIRECT、fork/回滚、1 万次槽位复用和废弃分支误命中检查。运行前核对分支基准的源码与模型文件 SHA-256，运行记录及测试/源码摘要保存于 `benchmarks/linux-kv-regression-5070-20261206.json`。此测试证据与 24 个分支性能样本、12 个文件读取消融分开保存。报告生成器另用 9 个损坏夹具核对缺样、重复、输出不一致、非有限时间、伪吞吐和环境变化均被拒绝。

## 在线三层闭环验收（2026-12-06）

新增 `TieredCache` 后，5070 首轮回归为 **64 项通过、0 跳过**；另跑 200000 个生命周期循环，共 1000000 次 put/retain/lookup/release/release。该循环是 CPU 身份/引用/槽位回收压力验证，不是百万次 GPU 迁移或服务长跑。覆盖 GPU 热页、混合三层、O_DIRECT、跨 sibling CUDA stream、共享与回滚、预算耗尽、I/O/DMA 隔离和错误传播。另验证取消任务不能突破物理队列深度，以及需求读不能因无关写完成而错误退出背压等待。

真实 Qwen3-0.6B、2K 前缀矩阵：decode 六模式各五轮，共 30 个独立进程；四分支场景五模式各五轮，共 25 个独立进程。全部正式样本完成且输出核对一致。逐位验证只比较独立分块 forward 最后 token 的完整词表 logits；正式 decode 核对全部生成 token ID，分支核对各次 forward 最后 token 的词表 logits 摘要，不代表所有位置 logits 或任务质量已验收。

原始证据：

- `benchmarks/linux-tiered-regression-5070-20261206.json`：64 项回归与生命周期压力。
- `benchmarks/linux-tiered-decode-5070-20261206.json`、`linux-tiered-branches-5070-20261206.json`：55 个正式样本及源码、模型、原生库 SHA256。
- `benchmarks/linux-tiered-profile-5070-20261206.json`：单独运行的诊断样本，33975 个 CUDA trace 事件；原始 trace 约 125MB，保留于隔离测试区，公开 JSON 记录摘要、大小及 SHA256。trace 不混入正式计时。
- `benchmarks/*before-admission*20261206.json` 与 `benchmarks/patches/tiered-before-admission.patch`：初版完整负结果。恢复补丁在隔离目录应用后，35 个实际源文件 SHA256 全部匹配。原始清单中的 `._*` 是早期 macOS 归档元数据，保留其摘要但不发布二进制内容。

源代码冻结后才运行正式矩阵；首轮报告现用 `--check-sources` 核对冻结的 b9d7852 归档，不宣称旧证据验证了后来修改的工作树。首轮 6 项报告检查覆盖缺样、重复、输出变更、非有限时间、伪吞吐、环境/库摘要变化、预算、回退、pending I/O 与恢复补丁；后续加入历史归档隔离检查。CI 执行 CPU 契约及报告再生，不能把 CPU runner 的 CUDA skip 计作 5070 验收。性能结论见[历史在线三层性能表](linux-tiered-performance.md)。

```sh
python scripts/validate_linux_tiered.py --require-cuda --cycles 200000 --output work/tiered-regression-new.json
# 正式矩阵与独立 profile 命令见 online-tiered-cache.md。
python scripts/report_linux_tiered.py --check-sources
python -m unittest discover -s tests -p test_report_linux_tiered.py -v
```

调试期间保留一次故障注入夹具失败及中止的试跑，不混入正式统计。夹具曾在第二个后台写入执行前撤销模拟故障，现保持故障直到关闭结束，最终 64 项重新通过。macOS 本轮仅复测下列 23 项 MLX 缓存契约，全部通过；没有在本地下载或运行大模型。

## 热路径交错对照（2026-12-06）

该轮 5070 回归 **67 项通过、0 跳过、0 失败、0 错误**，新增延迟堆与全表排序 oracle 对照、页表复用/失效/预算释放、非连续 BF16/FP32 与 batch=2 的融合尾页正确性测试。再次完成 200000 个 CPU 生命周期循环、1000000 次操作；不替代 GPU/I/O 长跑。macOS 再次用已有环境复测 23 项 MLX 缓存契约，无下载、无本地大编译。

正式对照共 **85 个独立进程**：新版 decode 六模式和四分支五模式各五轮共 55 个；冻结 b9d7852 的三种 tiered 模式在两场景各五轮共 30 个。旧/新相邻交错、轮换顺序，所有模式及轮次输出核对一致。运行器在起止核对源码、实际原生库与自身 SHA；结束后独立重新读取模型文件、两版源码、原生库与运行器，并记录四份 JSON 的 SHA256。验证不通过不生成完整表。

本轮原始证据：

- `benchmarks/linux-tiered-regression-hotpath-5070-20261206.json`：67 项回归与百万 CPU 生命周期操作。
- `benchmarks/linux-tiered-{decode,branches}-{hotpath,b9d7852}-5070-20261206.json`：四份完整正式报告，保留全部样本及负结果。
- `benchmarks/linux-tiered-hotpath-audit-5070-20261206.json`：独立测试后摘要复核及四报告文件 SHA256。
- `benchmarks/sources/tiered-{b9d7852,hotpath-20261206}.tar.gz`：两版实际执行源码；新版另含交错运行器。旧恢复补丁从旧归档起步，不从当前树恢复。

合计 12 项报告测试覆盖完整证据、损坏夹具、预算/后端、源码覆盖、历史/当前隔离、输出变更与测试后摘要。交付时 `--check-current` 对照本轮工作树；日后代码变化须另跑新证据，不能更新旧原始 JSON 迎合新代码。CI 仅对冻结归档再生表格，避免将历史性能永久绑定开发树。

```sh
python3 scripts/report_linux_tiered_hotpath.py --check-current
python3 scripts/report_linux_tiered.py --check-sources
python3 -m unittest discover -s tests -p 'test_report_linux_tiered*.py' -v
# 重新跑交错矩阵时使用独立目录，--baseline-root 指向冻结 b9d7852 源码。
python scripts/benchmark_linux_tiered_compare.py \
  --reference-report benchmarks/linux-tiered-decode-5070-20261206.json \
  --baseline-root work/source-b9d7852 \
  --model-dir /path/to/local/Qwen3-0.6B-snapshot \
  --native-library work/native/libliteinfer_store.so \
  --output-dir work/hotpath-rerun
```

相对同轮旧版，热页 decode / 分支耗时中位数减少 11.3% / 13.2%，受限 buffered 反而增加 4.8% / 2.0%；五轮范围跨过无收益点，不宣称显著性。解码热页对原生 GPU 仍慢 24.1%；分支单测例通过 5% 门槛，整体不通过。详见[热路径性能表](linux-tiered-hotpath-performance.md)。未验收更长上下文、真实 QSA、vLLM 服务、GPU 等待下降或八小时长跑。

## 2GiB 预算与 vLLM SSD

5070 完整 Linux/CUDA 回归新增至 96 项、0 跳过，另完成 20 万次 CPU 生命周期循环。新增动态页池实际释放与增长、同族 forward 边界、页表代际、失败传播和工作区按需分配。SSD 专项覆盖在途槽位不可回收、批内 ABA、最后有效副本保护、GPU 副本保留及容量不足错误。

vLLM 固定 0.34.0，独立环境运行真实外部工厂/跨请求/失败/drain 契约。存储微基准保留单 worker 负结果及四 worker 对照；两者均不能作为 DeepInfer + 3FS 的复现。驱动/报告检查验证时钟域、稳定空闲基线、CUDA 头文件隔离、历史请求计数窗口、矩阵覆盖和源码归档。

原始数据、环境、每组轮数、失败和预算判定见[预算与 SSD 实测](linux-budget-ssd-performance.md)。容量预检拒绝不是推理完成；同一会话动态页池归零不是整引擎显存归零；HF 多会话为 round-robin，不能称作 GPU 并行请求。校验逐位生成 token ID，不替代公开任务质量评价或八小时服务长跑。
表中显存达标计数只统计已完成且采样通过的样本；失败进程即使峰值低于预算，也不计通过。TTFT 在该组全部会话及轮次上合并，decode 吞吐按独立进程统计；四会话单轮的 TTFT 范围不是重复试验置信区间。
模型用原生 Cache 预热；HF 缓存池创建计入 TTFT，模型加载及 vLLM 引擎初始化不计请求墙钟。首次 JIT 可能计入，未逐轮清空编译缓存。旧矩阵成功 worker 的退出码没有单独保存；修订驱动明确记录退出码、拒绝打印成功后的非零退出，并用独立探针验收，不改写旧数据。
WSL/PyTorch OOM 字符串包含不合理的进程显存估计，错误摘要保留原文，不将该数字当计量结果。设备采样、torch allocated/reserved 及预算判定分别记录。

## macOS 轻量验证

macOS 低负载本地检查可复用已编译网关，并运行现有缓存契约；不安装依赖、不编译、不下载权重。以下 `python3` 须来自满足 `backends/mlx/pyproject.toml` 固定依赖的已有 Python 3.11+ 环境，不能直接使用系统 Python 3.9。MLX 契约使用微小状态张量，验证缓存读写与隔离，不作为真实模型吞吐或能耗结论：

```sh
python3 scripts/smoke_release.py --binary target/release/liteinfer
PYTHONPATH=backends/mlx:backends/mlx/tests HF_HUB_OFFLINE=1 \
  TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 -m unittest test_cache_index test_disk_cache test_prompt_cache test_cached_server -v
```

先启动 `examples/mock_backend.rs`，再用合成配置启动 LiteInfer：

```sh
cargo run --example mock_backend
cargo run --release -- --config config.toml serve
LITEINFER_API_KEY='本地测试Key' python3 scripts/benchmark.py \
  --url http://127.0.0.1:8787 --model local-model --label synthetic \
  --protocol openai --stream --requests 1000 --concurrency 10 \
  --output benchmarks/synthetic-local.json
```

脚本支持 `openai` / `anthropic` 和 JSON / SSE。`--label synthetic` 只测 HTTP、队列、协议转换与元数据开销。将 `--label` 设为 `real-model` 时，必须说明实际后端与模型；不要把合成报告与模型 token/s 混合。

## 可配置 N 验证（2026-11-17）

- `benchmarks/concurrency-scheduler.json`：N=1/2/3/8/32/256/1024，每组 4N 个调度任务，共 5304 个；通过屏障确实达到每组 N 活跃槽位，结束后许可全部回收。此报告不测 HTTP 或模型 token/s。
- `benchmarks/concurrency-http.json`：N=1/8/32/256，混合 OpenAI JSON/SSE 共 594 次请求，全部成功，活跃峰值分别为 1/8/32/256，无失败、拒绝或元数据丢弃。建连每 8 请求间隔 1ms，避免把本机 TCP backlog 的突发上限当成请求调度上限。
- `benchmarks/mlx-q4-components.json`、`mlx-q4-fused-components.json`、`mlx-fp16-components.json`：80M 真实权重直接调用可选 MLX BatchEngine，N=1/3/8，每个 N 完成 12 请求。使用预热缓存、固定输出长度、不启用 EOS；与下方 HTTP 推理报告的测试方法不同。融合并未稳定加速，因此默认关闭。

重建调度与 HTTP 报告：

```sh
LITEINFER_SCHEDULER_REPORT=benchmarks/concurrency-scheduler.json \
  cargo test --locked --test scheduler
LITEINFER_HTTP_REPORT=benchmarks/concurrency-http.json \
  cargo test --locked --test http http_pipeline_supports_configurable_n
```

MLX 的组件测试与实测脚本见 [推理优化文档](mlx-optimization.md)。Rust 网关不需要安装 MLX，MLX 测试需单独在 Apple Silicon 上运行。

## 模型管理验证（2026-11-17）

`benchmarks/model-management-verification.json` 记录 feng-30m 的真实验证：HuggingFace 配置检查、ModelScope 网页下载、独立环境安装、q4 转换、前向自检、API 别名 `gpt-6.5astra`、32K 输入和双协议请求。浏览器本地 JSON 校验与配置预览单独检查不发起网络请求。

插件测试需在已安装模型管理依赖的 Python 环境执行；Rust 和浏览器配置校验不依赖 MLX。32K 测试验证完整输入被处理及 usage 一致，不评价长文本记忆质量；缓存命中会显著改变预填充耗时，报告区分冷启动和缓存结果。

## 既有服务结果

- `benchmarks/synthetic-matrix.json`：14,000 次合成请求，OpenAI/Anthropic JSON/SSE，客户端并发 3、10、64、256；3 活跃请求峰值，过载按预算返回 429，无 5xx，元数据无丢弃。
- `benchmarks/real-model-matrix.json`：TaiChu-80M-SFT q4 和 AL-0-SFT q4 各 60 次请求，双协议、JSON/SSE，10 客户端并发全部成功；只验证服务与传输，不评价模型回答质量。
- `benchmarks/sdk-verification.json`：OpenAI Python SDK 3.51.0 与 Anthropic Python SDK 2.8.0，合成及两个本地模型各完成普通/流式调用。
- `benchmarks/html-transport-verification.json`：私有本地素材经 Anthropic 流式工具参数和回执完成传输，两模型 usage 与分词器核对；素材内容不进入仓库。

真实模型压测应先确认 GPU 空闲、后端端口和模型缓存，再逐步增加并发。3 路并发是入口预算，不保证 GPU token/s 为单路的三倍；应同时观察后端 Metal 内存、KV 缓存、预填充和输出长度。

## 故障判定

HTTP 429 表示入口容量或排队预算已满，属于保护行为；不应自动无限重试。5xx、SSE 缺 usage、缺完成事件、非法工具 JSON、断连未释放槽位属于失败。报告中的 `active=0`、`queued=0` 和 `records_dropped=0` 是结束验收条件。
