# Qwen4 状态域与赛题接入边界

核对日期：2026-12-06。此文是官方配置/接口审查和后续设计约束，不是 LiteInfer 已支持
Qwen4 的声明。当前 TieredCache 仍只接受已验证的 full-attention Qwen3/Llama。

## 官方配置已确认的事实

Qwen 官方于 2026-12-04 发布 Qwen4-35B-A3B。核对时模型仓库提交为
`849378c8db0d4537b7c6731738147378729d8920`。模型配置使用 `qwen4_moe` /
`qwen4_moe_text`，40 层，每四层为三层 Gated DeltaNet 和一层 QSA。
QSA 配置的 indexer_compress_ratio 为 4、indexer_budget 为 2048，indexer
为 4 个 query head、1 个 key head、head_dim=128；主 KV 为 2 头、head_dim=256。

同一配置含 GDN 的卷积/递归状态参数、PLE 的 n-gram 与卷积参数及 MTP。配置中的
`full_attention` 层标签不能单独证明它与普通 dense attention 相同，必须检查 model_type
及 indexer 参数。配置记录 transformers_version=5.26.0.dev0，这只是模型元数据，
不能据此认定某个已安装版本具备兼容实现。

以上依据为官方模型卡、固定提交配置及模型发布仓库；没有下载权重或运行该模型。
已原样保存 [config.json](../benchmarks/model-configs/qwen4-35b-a3b-849378c-config.json)，
SHA256 为 `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba`。

## 接入前必须逐项核实的状态

| 状态域 | 应管理的对象 | fork / rollback 必须验证 |
| --- | --- | --- |
| QSA 主 KV | 有稳定 token/block 身份的不可变满页与尾页 | 恢复长度、位置和内容；逻辑顺序独立于物理热度排序 |
| QSA indexer | 原始/压缩索引键、未封口压缩块和相关长度 | 与主 KV 处于同一个 checkpoint；裁剪不能留下废弃分支索引 |
| GDN | 递归状态与短卷积状态 | 按真实框架状态结构快照；不能仅截短 token KV 或共享可写状态 |
| PLE 运行时状态 | 依赖历史 token 的 n-gram 输入及卷积状态，具体字段待框架确认 | 相同 token 位置及局部历史；模型权重继续只读共享 |
| MTP / speculative | 预测分支拥有的 KV、indexer 和其他运行时状态 | 只接受的 token 对所有状态同时提交，其余同时回滚 |
| 位置及作用域 | RoPE/位置计数、模型 revision、adapter、租户等 | 禁止跨作用域命中；多模态路径另核对位置和输入元数据 |

这张表是状态审计清单，不能凭配置推断上述字段已全部位于一个 Cache 对象。接入时
必须在固定框架版本的实际源码中确认所有权、更新与重置接口，再设计原子快照边界。

## 迁移策略约束

1. 由框架 QSA 的选择结果触发主 KV 的需求加载/预取；不能自行改变 Top-K 结果以制造命中率。
2. 索引压缩粒度与存储页粒度分开，记录加载放大；热度排序不能改变语义 token 序号。
3. GDN 固定大小运行状态单独计量；不能把 dense 模型每 token 线性增长的 KV 公式套到所有混合层。
4. PLE 的大 n-gram embedding 表是模型权重，不是 KV；权重卸载或哈希表命中不能计入 KV 缓存收益。
5. 先做无迁移、CPU、SSD 和分支回滚的正确性对照，再测试长上下文；配置识别测试不能替代真实权重推理。

## 框架接入路径

vLLM 官方 V1 connector factory 支持 `kv_connector_module_path` 加载外部模块，
可作为不修改安装框架源码的接入口。必须固定版本、核对原生 block 所有权和异步完成
协议；不能仅因存在此配置就宣称当前 LiteInfer connector 或混合状态迁移已经实现。
正式测试还须记录基础 vLLM 的 prefix cache、混合状态和卸载配置，保持对照公平。

## 官方来源

- [Qwen4 发布仓库](https://github.com/QwenLM/Qwen4)
- [Qwen4-35B-A3B 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [固定提交 config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/config.json)
- [Transformers v5.25.0 Qwen4-Exp 文档：相关预览架构，不等于最终模型验证](https://huggingface.co/docs/transformers/v5.25.0/en/model_doc/qwen4_exp)
- [vLLM v0.31.0 connector factory](https://docs.vllm.ai/en/v0.31.0/api/vllm/distributed/kv_transfer/kv_connector/factory/)
