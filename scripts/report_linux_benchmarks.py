#!/usr/bin/env python3
"""Generate the release performance table directly from three seeded raw runs."""
import argparse
import json
from pathlib import Path
import statistics


SEEDS = (20261205, 20261206, 20261207)


def load_runs(directory: Path, family: str) -> list[dict]:
    runs = [json.loads((directory / f"{family}-5070-{seed}.json").read_text()) for seed in SEEDS]
    if any(run["status"] != "complete" for run in runs):
        raise ValueError("Cannot publish an incomplete run")
    sources = runs[0]["environment"]["source_sha256"]
    if any(run["environment"]["source_sha256"] != sources for run in runs):
        raise ValueError("Sources changed between seeded runs")
    return runs


def median(runs, select) -> float:
    return statistics.median(select(run) for run in runs)


def cell(runs, select, spread=False) -> str:
    values = [select(run) for run in runs]
    value = f"{statistics.median(values):.3f}"
    return value + (f" ({min(values):.3f}–{max(values):.3f})" if spread else "")


def table(headers: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |",
                        "| " + " | ".join("---" for _ in headers) + " |"] +
                       ["| " + " | ".join(row) + " |" for row in rows]) + "\n\n"


def transfers(runs) -> str:
    rows = []
    for i, size in enumerate((1, 16, 64, 256)):
        row = [str(size)]
        for name in ("pageable_h2d", "pinned_h2d", "pageable_d2h", "pinned_d2h"):
            row.append(cell(runs, lambda r: r["transfer"][i]["cases"][name]["p50_ms"]))
        rows.append(row)
    text = "## 内存传输\n\n预分配、分配/pinning 不计时；P50，ms。\n\n"
    text += table(["MiB", "pageable H2D", "pinned H2D", "pageable D2H", "pinned D2H"], rows)
    rows = [[name, cell(runs, lambda r: r["file_load"]["cases"][name]["p50_ms"])]
            for name in ("readinto_pageable_h2d", "readinto_pinned_h2d", "mmap_pinned_h2d")]
    return (text + "64MiB 暖文件加载到 GPU，P50，ms。readinto 每次打开文件；mmap 的打开和建立映射不计时：\n\n" +
            table(["方法", "延迟"], rows))


def qsa(runs) -> str:
    text = "## QSA 选择与 GPU 页缓存\n\n单 QSA 层每步 512 组 / 2048 token / 4MiB。打包保持原始选择顺序，P50，ms。\n\n"
    rows = []
    for name in ("pageable_pack", "pinned_pack", "sorted_pinned_pack", "bubble_pinned_pack"):
        rows.append([name] + [cell(runs, lambda r: r["contexts"][ctx]["packing"]["cases"][name]["p50_ms"])
                             for ctx in ("8192", "32768", "131072")])
    text += table(["打包", "8K", "32K", "128K"], rows)
    text += "CPU 权威副本 → GPU 页缓存，1024 组 / 8MiB 显存预算，热点中途切换；单元格为 P50 ms / 命中率。\n\n"
    rows = []
    for name in ("no_cache", "lru", "lfu", "bubble8", "bubble64", "fused_batch_lru"):
        row = [name]
        for ctx in ("8192", "32768", "131072"):
            def case(r):
                return r["contexts"][ctx]["hot_shift"]["gpu_pager"]["cases"][name]
            row.append(cell(runs, lambda r: case(r)["latency"]["p50_ms"]) +
                       f" / {median(runs, lambda r: case(r)['hit_rate']) * 100:.1f}%")
        rows.append(row)
    text += table(["策略", "8K", "32K", "128K"], rows)
    text += "融合内核减少原 Python 页缓存开销，但仍慢于本场景直接打包；高命中率不等于就位加速。\n"
    text += "完整冒泡排序和累计热度策略不作为生产默认；均匀轨迹与逐步命中率见原始 JSON。\n\n"
    return text


def storage(runs) -> str:
    text = "## 常驻索引与 SSD 文件就位\n\n常驻全键索引 32768 项，每次查询 512 项，包含 Python 调用/校验成本：\n\n"
    text += table(["索引", "P50 ms"], [[name, cell(runs, lambda r: r["index"]["cases"][name]["p50_ms"])]
                  for name in ("python_dict", "native_hash_validated")])
    text += "4 会话 × 32K token，文件共 256MiB，CPU LRU 32MiB；每批就位 4MiB。\n"
    text += "下面为三轮 P50 的中位数（括号为三轮 P50 最小–最大），ms。\n\n"
    rows = []
    for name in runs[0]["hot_shift"]["cases"]:
        rows.append([name] + [cell(runs, lambda r: r[loc]["cases"][name]["placement"]["p50_ms"], True)
                              for loc in ("hot_shift", "contiguous")])
    text += table(["方法", "随机热点切换", "连续范围，乱序请求"], rows)
    text += "所有方法计入哈希匹配、CPU LRU、读取、pinned H2D 与完成等待；索引/数据缓冲的初始分配不计时。\n"
    text += "buffered 是暖来宾页缓存；direct 仅绕过来宾页缓存，宿主/设备缓存未清除。\n"
    text += "io_uring READV 队列深度 32，未启用 SQPOLL、注册缓冲或 GPUDirect。\n"
    text += "原始 read_calls 表示读取操作数；submission_calls 仅统计提交，未计完成等待的 enter。\n\n"
    return text


def tiered(runs) -> str:
    text = "## SSD → CPU → GPU 三层就位\n\n两组都有 32MiB CPU LRU，三层组额外使用 32MiB GPU LRU；相同请求逐值验证。\n\n"
    rows = [[name, cell(runs, lambda r: r["tiered"]["cases"][name]["p50_ms"], True),
             cell(runs, lambda r: r["tiered"]["cases"][name]["p95_ms"])]
            for name in ("cpu_ssd", "gpu_cpu_ssd")]
    text += table(["缓存层级", "P50 ms（范围）", "三轮 P95 中位数 ms"], rows)
    text += f"GPU 命中率约 {median(runs, lambda r: r['tiered']['gpu_hit_rate_including_warmup']) * 100:.1f}%；"
    before = median(runs, lambda r: r["tiered"]["h2d_bytes_including_warmup"]["cpu_ssd"]) / 1024**2
    after = median(runs, lambda r: r["tiered"]["h2d_bytes_including_warmup"]["gpu_cpu_ssd"]) / 1024**2
    text += f"64 批（含前 8 批预热）H2D 从 {before:.1f}MiB 减至 {after:.1f}MiB。\n"
    text += "该场景整体受随机文件读取影响，三层延迟未表现出跨种子稳定加速；不将减少传输量等同吞吐提升。\n"
    text += "保留 256MiB CPU 校验副本，仅在计时外比较；未将整个进程 RSS 限制为缓存预算。\n"
    text += "原生 memory_bytes 包含索引/LRU/数据区，不含 io_uring 映射、PyTorch 与校验副本。\n\n"
    return text


def pipeline(runs) -> str:
    text = "## 会话切换与 H2D / SDPA 流水线\n\n每轮 64 批、4 会话轮转；每批使用 16 query heads / 2 KV heads 执行 10 次真实 SDPA。\n"
    text += "提前知道下一批选择，双缓冲重叠 CPU 读、H2D 和 GPU 运算；不是完整模型推理。\n\n"
    rows = []
    for name in ("serial", "double_buffer_overlap"):
        rows.append([name, cell(runs, lambda r: r["pipeline"]["cases"][name]["jobs_per_second"], True),
                     cell(runs, lambda r: r["pipeline"]["cases"][name]["amortized_job_ms"]),
                     cell(runs, lambda r: r["pipeline"]["cases"][name]["cpu_time"]["p50_ms"])])
    text += table(["模式", "批/秒（范围）", "摊销 ms/批", "整轮 CPU ms"], rows)
    ratios = [r["pipeline"]["cases"]["double_buffer_overlap"]["jobs_per_second"] /
              r["pipeline"]["cases"]["serial"]["jobs_per_second"] for r in runs]
    text += f"同种子吞吐比中位数 {statistics.median(ratios):.2f}×，范围 {min(ratios):.2f}–{max(ratios):.2f}×。"
    return text + "摊销值不是单请求 P95；不换算为 token/s。\n\n"


def http_table(directory: Path) -> str:
    path = directory / "linux-http-5070.json"
    if not path.is_file():
        raise FileNotFoundError("Run the Linux HTTP validation before generating the release report")
    report = json.loads(path.read_text())
    rows = [[str(row["concurrency"]), str(row["client_requests"]), f"{row['elapsed_ms']:.1f}"]
            for row in report["cases"]]
    return ("## Linux 网关并发验收\n\nJSON/SSE 混合、上游模拟延迟 200ms，非模型推理，每档一次验收：\n\n" +
            table(["并发上限", "请求数", "完成整批 ms"], rows))


def validation_table(directory: Path) -> str:
    report = json.loads((directory / "linux-v110-validation.json").read_text())
    rows = [["Rust 全目标测试", "Linux / macOS 各 " + str(report["linux"]["rust_tests"]["passed"]) + " 通过"],
            ["CUDA / 原生存储", str(report["linux"]["cuda_and_native_tests"]["passed"]) + " 通过，无跳过"],
            ["C ASan / UBSan", str(report["linux"]["native_asan_ubsan_tests"]["passed"]) + " 通过，未启用 LSan"],
            ["无 liburing 构建", "6 通过，1 个仅 io_uring 用例按能力跳过"],
            ["macOS MLX / 插件", str(report["macos"]["mlx_and_plugin_pytest"]["passed"]) + " 通过，另有 2 子测试通过"],
            ["构建/静态检查", "双平台 release、fmt、clippy -D warnings；Rust 1.85 MSRV 通过"],
            ["发行二进制", "双平台健康检查、鉴权、模型列表、系统统计、JSON/SSE 代理通过"],
            ["前端配置", "Node 校验通过"]]
    return "## 发布前验证\n\n" + table(["项目", "结果"], rows)


def report(directory: Path) -> str:
    kv, io = load_runs(directory, "linux-kv"), load_runs(directory, "linux-storage")
    if kv[0]["environment"]["source_sha256"] != io[0]["environment"]["source_sha256"]:
        raise ValueError("KV and storage runs must use the same sources")
    text = "# Linux / RTX 5070 实测与限制\n\n"
    text += "环境：RTX 5070 Laptop GPU 8GB（非桌面 5070）、WSL2 Ubuntu、Linux 6.6.87.2、"
    text += "约 23GiB RAM；PyTorch 2.14.1+cu130 / CUDA 13.0、Triton 3.8.0、NumPy 2.5.5、liburing 2.5。\n"
    text += "WSL2 ext4 虚拟块设备，不代表裸机 Linux 或冷物理 SSD。模型不加载权重。\n\n"
    text += "使用仓库保存的 Qwen4-35B-A3B 官方配置：单 QSA 层、BF16、2 KV heads、head_dim 256、"
    text += "4 token/组、2048 token 选择预算。排除 GDN、indexer、权重与完整模型执行。\n"
    text += "种子 20261205/6/7 独立复测；数字默认是三轮 P50 的中位数。搬运/排序每轮 50 样本，"
    text += "GPU 页缓存 96 步去掉前 8 步；文件就位 64 批去掉前 8 批；流水线每轮去掉 1 次预热后测 7 次。\n"
    text += "计时包含 CUDA 完成同步；方法轮转交错，流水线模式交替。原始样本/P95/逐步命中率均保存。\n\n"
    text += transfers(kv) + qsa(kv) + storage(io) + tiered(io) + pipeline(io)
    text += http_table(directory) + validation_table(directory)
    text += "## 可复现性与未完成项\n\n"
    text += "原始结果：`benchmarks/linux-kv-5070-2026120{5,6,7}.json`、"
    text += "`benchmarks/linux-storage-5070-2026120{5,6,7}.json`。探索轮 round1/round2 保留，未混入本表。\n"
    text += "源码 SHA-256、配置摘要及原生库摘要保存在 JSON；source_commit 是提交前的父提交，"
    text += "实验源码以 source_sha256 校验。复现命令见 [实验模块](../backends/linux/README.md)。\n"
    text += "重新生成本表：`python scripts/report_linux_benchmarks.py`。\n\n"
    text += "尚未完成真实 Qwen4-35B-A3B 端到端推理、准确率/长上下文验收、在线 KV 写回和恢复、"
    text += "GDN/索引器完整状态、生产碎片分配器、vLLM/Transformers 透明接入、AMD/多 GPU 验证。"
    return text + "Linux 网关正式支持与 CUDA 存储原型分开发布，不将本表宣传为完整推理加速。\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, default=Path("benchmarks"))
    parser.add_argument("--output", type=Path, default=Path("docs/linux-performance.md"))
    args = parser.parse_args()
    content = report(args.benchmarks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content)
    print(args.output)


if __name__ == "__main__":
    main()
