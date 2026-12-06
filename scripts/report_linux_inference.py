#!/usr/bin/env python3
"""Regenerate the real-weight Linux inference table from complete raw runs."""
import argparse
import json
from pathlib import Path
import statistics


def median(rows: list[dict], select) -> float:
    return statistics.median(select(row) for row in rows)


def result_table(report: dict) -> str:
    text = ("| 输入 token | 会话 | 缓存 | decode token/s（最小–最大） | 含 prefill 输出 token/s | TTFT 中位数 ms | token 间隔中位数 ms | GPU allocated 峰值 MiB | 额外 GPU 峰值 MiB | 结束 PSS MiB | CPU 核当量 |\n"
            "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
    for context in report["settings"]["contexts"]:
        for sessions in report["settings"]["sessions"]:
            for mode in ("dynamic_gpu", "dynamic_cpu_offload", "paged_buffered", "paged_direct"):
                rows = [r for r in report["runs"] if (r["context"], r["sessions"], r["mode"]) == (context, sessions, mode)]
                if len(rows) != report["settings"]["trials"]:
                    raise ValueError("Incomplete inference matrix")
                rates = [r["decode_tokens_per_s"] for r in rows]
                first = median(rows, lambda r: statistics.median(r["ttft_ms_by_session"]))
                interval = median(rows, lambda r: statistics.median([v for session in r["inter_token_ms_by_session"] for v in session]))
                peak = median(rows, lambda r: r["gpu_peak_allocated_bytes"] / 2**20)
                extra = median(rows, lambda r: (r["gpu_peak_allocated_bytes"] - r["gpu_initial_allocated_bytes"]) / 2**20)
                pss = median(rows, lambda r: r["memory_after"]["Pss_bytes"] / 2**20)
                total = median(rows, lambda r: r["total_output_tokens_per_s"])
                cores = median(rows, lambda r: r["cpu_seconds"] / r["wall_seconds"])
                text += f"| {context} | {sessions} | {mode} | {statistics.median(rates):.2f} ({min(rates):.2f}–{max(rates):.2f}) | {total:.2f} | {first:.1f} | {interval:.1f} | {peak:.1f} | {extra:.1f} | {pss:.1f} | {cores:.2f} |\n"
    return text


def render(report: dict, source: Path, disk_validation: dict) -> str:
    if report["status"] != "complete" or not report["all_generated_ids_equal"]:
        raise ValueError("Only complete, generation-verified reports may be published")
    validation = report["validation"]
    if not validation["all_logits_bitwise_equal"]:
        raise ValueError("Real-weight logits validation failed")
    direct = disk_validation["validation"]
    if (disk_validation["status"] != "complete" or not direct["all_logits_bitwise_equal"]
            or direct["max_abs_difference"] != 0 or direct["swap"]["hits"] != 0
            or direct["swap"]["read_bytes"] <= 0
            or disk_validation["model_files_sha256"] != report["model_files_sha256"]):
        raise ValueError("Forced disk-read validation is missing or inconsistent")
    text = "# Linux 真实权重推理结果\n\n"
    text += "本表执行源码固定于 `26d7be1`，原始 SHA-256 与该提交匹配；后续 fork/回滚共享优化单独测量，不覆盖本基线。\n\n"
    text += f"模型：`{report['model_id']}`，revision `{report['revision']}`，BF16 / SDPA。\n"
    text += f"环境：`{validation['environment']}`。原始结果：`{source.as_posix()}`。\n\n"
    settings = report["settings"]
    contexts = "/".join(map(str, settings["contexts"]))
    sessions = "/".join(map(str, settings["sessions"]))
    text += (f"每种配置 {settings['trials']} 个独立进程样本，{contexts} 输入 token、固定 {settings['new_tokens']} 个输出 token，{sessions} 个会话轮转；"
             "四种模式轮转运行，固定公开提示，不按 EOS 提前终止。下表默认取各轮指标中位数；"
             "TTFT/间隔先在每轮会话内合并取中位数。范围公开反映短测波动，不据此作显著性或生产 P95 承诺。\n\n")
    text += result_table(report)
    text += (f"\n另做 CPU LRU=0 的 O_DIRECT 验证：实际读取 {direct['swap']['read_bytes'] / 2**20:.0f}MiB，"
             f"{direct['swap']['read_calls']} 次读取，0 次 LRU 命中；完整 logits 仍逐位一致。"
             "此补充验证与性能计时分开，原始文件见同目录的 `*-validation.json`。\n")
    text += ("\n真实权重 logits 跨页/分块/增量验证逐位相同，最大绝对差为 0；所有模式/轮次生成 token ID 一致。"
             "这证明这些测试输入下的无损一致性，不代表通用任务准确率或长上下文质量通过。\n\n"
             "这些数据不支持将分页交换设为默认加速路径。它用文件后备页降低 GPU 历史 KV 驻留，代价是 CPU 调度、校验、读写、"
             "重建和层间 H2D 开销；需同时查看实际吞吐与内存，而不能将显存降低等同加速。\n\n"
             "模型加载与分词不计时，Cache 构造计入；TTFT 包括会话轮转等待，decode 吞吐为聚合值，非单请求速率。"
             "额外 GPU 峰值相对测量前 PyTorch allocated，包含 KV 之外的工作区；结束 PSS 为快照。"
             "CPU 核当量为进程 CPU 秒/墙钟秒，非系统总占用百分比。"
             f"CPU LRU 每会话 {settings['cpu_mib']}MiB，另有尾页/scratch、元数据、pinned 拼接、权重与运行时；它不是进程 RAM 限额。\n\n"
             "RTX 5070 Laptop 8GB、WSL2 虚拟 ext4；buffered 和 direct 分开，O_DIRECT 只绕过来宾页缓存，"
             "不代表裸机冷 SSD。没有测最大可用上下文，也没有完成 Qwen4/QSA/GDN、HTTP 服务或 vLLM 接入。"
             "复现方式见 [在线 KV 接入](linux-inference.md)，原始 JSON 保存模型文件和执行源码摘要。\n")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("benchmarks/linux-inference-qwen3-5070-20261206.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/linux-inference-performance.md"))
    parser.add_argument("--validation", type=Path, default=Path("benchmarks/linux-inference-qwen3-5070-20261206-validation.json"))
    args = parser.parse_args()
    args.output.write_text(render(json.loads(args.input.read_text()), args.input,
                                 json.loads(args.validation.read_text())))
    print(args.output)
