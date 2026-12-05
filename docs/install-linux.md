# Linux 部署与支持范围

v1.1.0 支持 Linux x86_64 GNU Rust API 网关；发行包基于 Ubuntu 22.04 构建。
Linux 网关连接已运行的 OpenAI 兼容后端，不安装 MLX。网页受管 MLX 安装仍仅支持
Apple Silicon；系统 CPU/内存/磁盘统计跨平台，macOS 专用温度/功耗信息在 Linux 为空。

## 安装

从 GitHub Release 下载 `liteinfer-x86_64-unknown-linux-gnu.tar.gz` 和同名 `.sha256`，
在同一目录校验、解压：

```sh
sha256sum -c liteinfer-x86_64-unknown-linux-gnu.tar.gz.sha256
mkdir liteinfer-1.1.0
tar -xzf liteinfer-x86_64-unknown-linux-gnu.tar.gz -C liteinfer-1.1.0
cd liteinfer-1.1.0
./liteinfer --version
cp examples/config-linux.toml config.toml
./liteinfer check
export LITEINFER_ADMIN_KEY="$(openssl rand -hex 32)"
export LITEINFER_API_KEY="$(openssl rand -hex 32)"
./liteinfer serve
```

先保存两个环境变量到自己的密码管理器。API 和管理密钥分别使用，勿写入仓库。
控制台默认位于 `http://127.0.0.1:8787/`。启动前先在 `127.0.0.1:8081` 配置模型后端，
将服务别名设为 `local-model`；`context_length`、工具和视觉能力按实际后端调整。
可以使用 vLLM 的 `--served-model-name local-model --port 8081`，或 llama.cpp server
的 `--alias local-model --port 8081`。后端版本、模型架构和量化格式须由该后端支持；
LiteInfer 转发协议不代表后端自动支持 Qwen4。

## systemd

`examples/liteinfer.service` 提供独立动态用户、持久状态目录及 65536 文件句柄限额。
将二进制放到 `/usr/local/bin/liteinfer`，配置放到 `/etc/liteinfer/config.toml`，
其中数据库路径改成 `/var/lib/liteinfer/state.sqlite3`。
将上述密钥以 `LITEINFER_ADMIN_KEY=...` 和 `LITEINFER_API_KEY=...` 两行写入
`/etc/liteinfer/liteinfer.env`，文件设为 root 所有、权限 600。随后：

```sh
sudo install -m 644 examples/liteinfer.service /etc/systemd/system/liteinfer.service
sudo systemctl daemon-reload
sudo systemctl enable --now liteinfer
sudo systemctl status liteinfer
```

该单元仅启动网关；模型后端单独管理。WSL2 只有启用 systemd 后才能使用该单元，
否则直接运行 `serve`。高并发压测需要足够文件描述符，交互 shell 可先执行
`ulimit -n 65536`；网关并发仍应与后端容量和实际内存匹配。

## CUDA / 异构 KV 实验

详见 [实验入口](../backends/linux/README.md)和[实测性能表](linux-performance.md)。
这是可单独运行、逐值校验的存储/就位原型，未自动改写 vLLM、Transformers 或模型代码。
不加载模型权重、不提供 Qwen4 完整推理和 token/s 保证。
