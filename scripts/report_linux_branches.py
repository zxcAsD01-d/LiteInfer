#!/usr/bin/env python3
"""Render only complete, output-verified branch and direct-read experiments."""
import argparse
import json
import math
from pathlib import Path
import statistics

MODES = ("gpu_clone", "paged_replay", "paged_fork_serial", "paged_fork_merged")


def med(rows, select):
    return statistics.median(select(row) for row in rows)


def validate(report):
    if report["status"] != "complete" or not report["all_branch_logits_equal"]:
        raise ValueError("Incomplete or unequal branch outputs")
    settings = report["settings"]
    expected = {(c, m, t) for c in settings["contexts"] for m in MODES for t in range(settings["trials"])}
    actual = [(r["context"], r["mode"], r["trial"]) for r in report["runs"]]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Missing or duplicate branch samples")
    for context in settings["contexts"]:
        rows = [r for r in report["runs"] if r["context"] == context]
        for row in rows:
            if (row["status"] != "complete" or row["logits_sha256"] != rows[0]["logits_sha256"]
                    or len(row["logits_sha256"]) != 4 * settings["branches"]):
                raise ValueError("Branch logits verification is inconsistent")
            if row["mode"].startswith("paged_") and (row["io"]["hits"] or row["io"]["read_bytes"] <= 0):
                raise ValueError("Direct branch comparison must miss the CPU cache")
            if row["mode"].startswith("paged_fork") and row["rollback_hits"] != 3 * settings["branches"]:
                raise ValueError("Missing successful rollback operations")
            if (not math.isfinite(row["wall_seconds"]) or row["wall_seconds"] <= 0
                    or row["environment"] != report["runs"][0]["environment"]):
                raise ValueError("Invalid timing or inconsistent measurement environment")
    validate_reads(report["direct_read_ab"])


def validate_reads(rows):
    expected = {(layout, mode, trial) for layout in ("sequential", "shuffled")
                for mode in ("per_page", "merged_1mib") for trial in range(3)}
    actual = [(row["layout"], row["mode"], row["trial"]) for row in rows]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Missing or duplicate direct-read A/B samples")
    for row in rows:
        if (row["hits"] or row["read_bytes"] != 32 * 2**20
                or not math.isfinite(row["wall_seconds"]) or row["wall_seconds"] <= 0
                or not math.isclose(row["payload_mib_per_s"], 32 / row["wall_seconds"])):
            raise ValueError("Invalid direct-read timing, bytes or throughput")


def comparison(report):
    context = max(report["settings"]["contexts"])
    groups = {mode: [row for row in report["runs"]
                     if row["context"] == context and row["mode"] == mode] for mode in MODES}
    times = {mode: med(rows, lambda row: row["wall_seconds"]) for mode, rows in groups.items()}
    merged = times["paged_fork_merged"]
    return (f"\n在 {context} token、{report['settings']['branches']} 个保留分支下，"
            f"合并读取相对共享逐页路径的耗时中位数减少 {100 * (1 - merged / times['paged_fork_serial']):.1f}%，"
            f"相对分页重放的完整场景耗时比为 {times['paged_replay'] / merged:.2f} 倍；"
            f"但其耗时仍为 GPU 完整复制对照的 {merged / times['gpu_clone']:.2f} 倍。"
            "共享策略减少文件后备页与写入，代价仍是搬运和重建开销，不能将这组收益表述为优于 GPU 常驻。\n")


def branch_table(report):
    text = ("| 前缀 token | 模式 | 完整耗时 s（最小–最大） | 恢复操作中位数 ms | GPU allocated 峰值 MiB | 结束 PSS MiB | CPU 核当量 | 结束唯一页 | 累计写入 MiB | 文件 read 调用 |\n"
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
    for context in report["settings"]["contexts"]:
        for mode in MODES:
            rows = [r for r in report["runs"] if r["context"] == context and r["mode"] == mode]
            times = [r["wall_seconds"] for r in rows]
            restore = med(rows, lambda r: statistics.median(r["rollback_ms"]))
            gpu = med(rows, lambda r: r["gpu_peak_allocated_bytes"] / 2**20)
            pss = med(rows, lambda r: r["memory_after"]["Pss_bytes"] / 2**20)
            cores = med(rows, lambda r: r["cpu_seconds"] / r["wall_seconds"])
            pages = med(rows, lambda r: r["live_unique_pages"])
            writes = med(rows, lambda r: r["io"]["written_bytes"] / 2**20)
            calls = med(rows, lambda r: r["io"]["read_calls"])
            text += f"| {context} | {mode} | {statistics.median(times):.3f} ({min(times):.3f}–{max(times):.3f}) | {restore:.3f} | {gpu:.1f} | {pss:.1f} | {cores:.2f} | {pages:.0f} | {writes:.1f} | {calls:.0f} |\n"
    return text


def storage_table(report):
    text = ("| 物理布局 | 读取方式 | 有效载荷 MiB/s（最小–最大） | 32MiB read 调用 | CPU 秒 |\n"
            "| --- | --- | ---: | ---: | ---: |\n")
    for layout in ("sequential", "shuffled"):
        for mode in ("per_page", "merged_1mib"):
            rows = [r for r in report["direct_read_ab"] if r["mode"] == mode and r["layout"] == layout]
            if len(rows) != 3 or any(r["hits"] or r["read_bytes"] != 32 * 2**20 for r in rows):
                raise ValueError("Invalid direct-read comparison")
            rates = [r["payload_mib_per_s"] for r in rows]
            text += f"| {layout} | {mode} | {statistics.median(rates):.1f} ({min(rates):.1f}–{max(rates):.1f}) | {med(rows, lambda r: r['read_calls']):.0f} | {med(rows, lambda r: r['cpu_seconds']):.4f} |\n"
    return text


def render(report, source):
    validate(report)
    settings = report["settings"]
    text = "# Linux 框架 KV：fork、回滚与 SSD 读取实测\n\n"
    text += (f"Qwen3-0.6B 真实 BF16 权重，revision `{report['revision']}`；"
             f"{report['runs'][0]['environment']}。RTX 5070 Laptop 8GB / WSL2 虚拟 ext4。\n\n")
    text += (f"每种配置 {settings['trials']} 个独立进程，{settings['branches']} 个保留分支；"
             "每分支 A/B 各追加 8 token、回滚到根、重访 A/B 各做 1 token 探测。"
             "所有模式与轮次的每次分支完整最终 logits 摘要一致；分页模式 CPU LRU=0、O_DIRECT，实际读取文件。"
             "固定可复现短负载，范围公开反映波动，不作显著性或生产 P95 承诺。\n\n")
    if report.get("recoveries"):
        text += ("SSH 中断后校验相同源码与权重，仅补缺失样本；恢复时间和保留样本数记录在原始 JSON 的 recoveries 中，"
                 "没有丢弃或挑选已完成结果。\n\n")
    text += branch_table(report)
    text += comparison(report)
    text += ("\n完整耗时包含 Cache 构造、前缀 forward、分支复制/共享、checkpoint、rollback、后续 forward，"
             "不含模型加载、分词、输出摘要计算；这是 agent 分支场景耗时，不是普通 decode token/s。"
             "GPU 对照保留完整复制的 snapshot，paged_replay 在恢复时重新计算相同分块前缀；"
             "共享两组使用相同页引用策略，仅切换逐页/合并读取。恢复中位数包含相应的复制、重放或引用恢复。\n\n"
             "未对比 vLLM 原生 PagedAttention/前缀共享，因此不能据此认定优于已有框架的原生共享路径。\n\n"
             "GPU allocated 峰值包含权重与当前工作区；PSS 为结束快照，CPU 核当量=进程 CPU 秒/墙钟秒。"
             "结束唯一页只计文件后备完整页，不含尾页或 checkpoint 尾页，不能作为进程内存降幅。"
             "共享 root 及子分支共用页文件；累计写入还包含重放中已关闭的 Cache。\n\n")
    text += "## 独立文件读取消融\n\n"
    text += storage_table(report)
    text += ("\n128 个 256KiB 页、32MiB 有效载荷，每组 3 次轮转读取；最多 1MiB 合并，逐页 SHA-256 在计时内，"
             "逐字节顺序核对在计时外。打散布局不填补空洞，不应假定获得连续读取收益。"
             "O_DIRECT 只绕过来宾页缓存，宿主/设备缓存未控制，不是冷 SSD/NAND 吞吐。\n\n")
    text += (f"原始数据：`{source.as_posix()}`，保存模型文件和执行源码 SHA-256。"
             "本组优化只针对显式 fork/rollback 和连续物理页，不能据此声称普通密集注意力推理全面提速、"
             "GPU 热页动态迁移完成、自动跨请求前缀匹配、vLLM 或混合 QSA/GDN 已适配。"
             "调用和赛题缺口见 [框架 KV 管理](linux-framework-kv.md)，原始普通 decode 负结果见 [推理基线](linux-inference-performance.md)。\n")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("benchmarks/linux-branches-qwen3-5070-20261206.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/linux-branches-performance.md"))
    args = parser.parse_args()
    args.output.write_text(render(json.loads(args.input.read_text()), args.input))
    print(args.output)
