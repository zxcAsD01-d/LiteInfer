#!/usr/bin/env python3
"""Validate and render the interleaved old/new Linux tiered-cache trials."""
import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
from statistics import median

from benchmark_linux_tiered_compare import BASELINE_MODES
from report_linux_tiered import (ROOT, execution_sources, io_metric, range_cell, read,
                                 snapshot_sources, validate_sample, verify_sources)

SNAPSHOT = ROOT / "benchmarks/sources/tiered-hotpath-20261206.tar.gz"
SNAPSHOT_SHA256 = "052d714c95324c2f0777e3449de1662931531a1be8972b573f3163c2691195bd"
STEM = "linux-tiered-{}-{}-5070-20261206.json"
AUDIT = "linux-tiered-hotpath-audit-5070-20261206.json"


def signature(row: dict):
    return (row["validation"]["logits_sha256"],
            row.get("generated_token_ids", row.get("logits_sha256")))


def read_baseline(path: Path, candidate: dict) -> tuple[dict, dict]:
    data = json.loads(path.read_text())
    expected = {(scenario, 2048, mode, trial) for scenario in data["settings"]["scenarios"]
                for mode in BASELINE_MODES for trial in range(5)}
    actual = [(r["scenario"], r["context"], r["mode"], r["trial"]) for r in data["runs"]]
    settings = lambda d: {k: v for k, v in d["settings"].items() if k != "modes"}
    if (data["status"] != "complete" or len(actual) != len(expected) or set(actual) != expected
            or settings(data) != settings(candidate)
            or set(data["settings"]["modes"]) != set(BASELINE_MODES)):
        raise ValueError("Incomplete or differently configured old-version matrix")
    verify_sources(data)
    if set(execution_sources(data)) != set(snapshot_sources()):
        raise ValueError("Baseline executed source coverage differs")
    groups = defaultdict(list)
    reference = signature(candidate["runs"][0])
    for row in data["runs"]:
        if row["status"] != "complete" or signature(row) != reference:
            raise ValueError("Old/new output mismatch or failed sample")
        validate_sample(row, data)
        groups[(row["scenario"], row["context"], row["mode"])].append(row)
    return data, groups


def validate_identity(reports: list[dict], sources: dict) -> None:
    keys = ("timestamp_utc", "kernel", "python", "model_id", "revision",
            "model_files_sha256", "native_library_sha256", "driver_sha256", "ordering")
    first = reports[0]
    expected_driver = hashlib.sha256(sources["scripts/benchmark_linux_tiered_compare.py"]).hexdigest()
    for report in reports:
        if any(report[k] != first[k] for k in keys):
            raise ValueError("Comparison execution/model/library fingerprints differ")
        if report["runs"][0]["environment"] != first["runs"][0]["environment"]:
            raise ValueError("Comparison worker environments differ")
        if report["driver_sha256"] != expected_driver:
            raise ValueError("Executed comparison driver differs from its snapshot")


def validate_tables(data: dict) -> None:
    for row in data["runs"]:
        if not row["mode"].startswith("tiered"):
            continue
        for session in row["cache"]["sessions"]:
            for name in ("page_table_uploads", "page_table_hits"):
                value = session.get(name)
                if type(value) is not int or value < 0:
                    raise ValueError("Missing or invalid page-table telemetry")


def validate_audit(directory: Path, reports: list[dict]) -> None:
    audit = json.loads((directory / AUDIT).read_text())
    names = [STEM.format(s, v) for s in ("decode", "branches")
             for v in ("hotpath", "b9d7852")]
    actual = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in names}
    sizes = {name: len(data["runs"]) for name, data in zip(names, reports)}
    if (audit["status"] != "complete" or audit["all_recorded_source_hashes_match"] is not True
            or audit["report_sha256"] != actual
            or audit["report_rows"] != sizes):
        raise ValueError("Post-run report/source audit differs")
    for name in ("model_files_sha256", "native_library_sha256", "driver_sha256"):
        if audit[name] != reports[0][name]:
            raise ValueError("Post-run model/library/driver fingerprint differs")
    if datetime.fromisoformat(audit["timestamp_utc"]) < datetime.fromisoformat(reports[0]["timestamp_utc"]):
        raise ValueError("Post-run audit predates the benchmark")


def collect(directory: Path, check_current=False) -> tuple[dict, list[dict]]:
    frozen = snapshot_sources(SNAPSHOT, SNAPSHOT_SHA256)
    groups, reports = {}, []
    for scenario in ("decode", "branches"):
        path = directory / STEM.format(scenario, "hotpath")
        candidate, values = read(path, True, sources=frozen)
        validate_tables(candidate)
        if check_current:
            verify_sources(candidate, historical=False)
            driver = ROOT / "scripts/benchmark_linux_tiered_compare.py"
            if hashlib.sha256(driver.read_bytes()).hexdigest() != candidate["driver_sha256"]:
                raise ValueError("Current comparison driver differs from executed evidence")
        baseline, old = read_baseline(directory / STEM.format(scenario, "b9d7852"), candidate)
        reports.extend((candidate, baseline))
        for variant, rows in (("hotpath", values), ("b9d7852", old)):
            groups.update({(s, variant, mode): r for (s, _, mode), r in rows.items()})
    validate_identity(reports, frozen)
    if execution_sources(reports[0]) != execution_sources(reports[2]):
        raise ValueError("Candidate decode/branch sources differ")
    if execution_sources(reports[1]) != execution_sources(reports[3]):
        raise ValueError("Baseline decode/branch sources differ")
    validate_audit(directory, reports)
    return groups, reports


def comparison_section(groups: dict) -> list[str]:
    lines = ["", "## 同轮旧版对照", "",
        "| 场景 | 模式 | b9d7852 完整秒 | 新版完整秒 | 耗时变化 | 逐轮旧/新耗时比范围 |",
        "| --- | --- | ---: | ---: | ---: | ---: |"]
    for scenario in ("decode", "branches"):
        for mode in BASELINE_MODES:
            old, new = (groups[(scenario, variant, mode)] for variant in ("b9d7852", "hotpath"))
            before, after = (median(r["wall_seconds"] for r in rows) for rows in (old, new))
            pairs = {r["trial"]: r["wall_seconds"] for r in old}
            ratios = [pairs[r["trial"]] / r["wall_seconds"] for r in new]
            lines.append(f"| {scenario} | {mode} | {before:.3f} | {after:.3f} | "
                         f"{(after / before - 1) * 100:+.1f}% | {min(ratios):.3f}–{max(ratios):.3f} |")
    lines.extend(["", "负值表示耗时减少。每组仅五个独立进程；逐轮范围展示波动，不宣称统计显著性。",
        "组合改动包含批量页访问、延迟堆刷新、逐层页表复用及单 token 尾页/gather 融合，",
        "不能把组合收益全部归因于某个 GPU 内核，也不能称为 Linux 操作系统内核加速。"])
    return lines


def gate_section(groups: dict) -> list[str]:
    lines = ["", "## 验收结论", ""]
    for scenario in ("decode", "branches"):
        wall = lambda mode: median(r["wall_seconds"] for r in groups[(scenario, "hotpath", mode)])
        ratio = wall("tiered_hot") / wall("dynamic_gpu")
        gate = "通过" if ratio <= 1.05 else "未通过"
        lines.append(f"- {scenario}：热页路径 / 原生 GPU 完整耗时为 {ratio:.3f} 倍，5% 门槛{gate}；"
                     f"同步分页 / 受限三层耗时比为 {wall('paged') / wall('tiered_constrained'):.3f} 倍。")
    lines.extend(["", "这仍是 2K、单会话、一个真实小模型的矩阵；未验收 1.2 倍主矩阵几何平均、",
        "GPU 迁移等待下降 30%、两倍有效上下文、vLLM 原生块集成、QSA 混合状态或八小时服务长跑。",
        "逐块监控继续记录每次访问及时间；延迟堆刷新不会跳过热度更新。GPU 页表按层复用，",
        "映射变化时重新上传；其 GPU/锁页 CPU 字节均计入 workspace 预算。",
        "满页仍是不可变共享页，私有尾页仅在不封口的单 token 更新中走融合内核。"])
    return lines


def resource_section(groups: dict) -> list[str]:
    lines = ["", "## 迁移、共享和页表开销", "",
        "| 场景 | 新版模式 | GPU 满页命中 | SSD 读取 MiB | read 调用 | 阻塞 poll 秒 | 引用节约 MiB | 页表上传 / 复用 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for (scenario, variant, mode), rows in sorted(groups.items()):
        if variant != "hotpath" or not mode.startswith("tiered"):
            continue
        value = lambda name: median(io_metric(r, name) for r in rows)
        tables = lambda name: median(sum(s[name] for s in r["cache"]["sessions"]) for r in rows)
        hits = median(100 * io_metric(r, "gpu_hits") / io_metric(r, "reads") for r in rows)
        lines.append(f"| {scenario} | {mode} | {hits:.1f}% | {value('read_bytes') / 2**20:.1f} | "
            f"{value('read_calls'):.0f} | {value('io_wait_ns') / 1e9:.3f} | "
            f"{value('reference_saved_bytes') / 2**20:.1f} | "
            f"{tables('page_table_uploads'):.0f} / {tables('page_table_hits'):.0f} |")
    lines.extend(["", "阻塞 poll 含完成处理与校验，不是 GPU stall。GPU 满页命中为 gpu_hits/reads，",
        "不含私有尾页。页表上传/复用是各会话工作区的计数之和，按每轮聚合后取中位数。"])
    return lines


def table_section(groups: dict) -> list[str]:
    lines = ["| 场景 | 新版模式 | n | 完整秒：中位数 (最小–最大) | decode token/s | GPU peak MiB | CPU 核当量 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for (scenario, variant, mode), rows in sorted(groups.items()):
        if variant != "hotpath":
            continue
        rate = f"{median(r['decode_tokens_per_s'] for r in rows):.2f}" if scenario == "decode" else "—"
        lines.append(f"| {scenario} | {mode} | {len(rows)} | {range_cell([r['wall_seconds'] for r in rows])} | "
            f"{rate} | {median(r['gpu_peak_allocated_bytes'] for r in rows) / 2**20:.1f} | "
            f"{median(r['cpu_seconds'] / r['wall_seconds'] for r in rows):.2f} |")
    return lines


def render(directory: Path, check_current=False) -> str:
    groups, _ = collect(directory, check_current)
    lines = ["# KV 热路径优化：交错独立进程实测（2026-12-06）", "",
        "RTX 5070 Laptop 8GB / WSL2 Linux；Qwen3-0.6B BF16，模型 revision、预算、",
        "框架和原生库与首轮固定。新版 55 个样本，旧版三种 tiered 模式 30 个样本，共 85 个。",
        "每组五轮，旧/新相邻交错并轮换顺序；两版使用同一个实际编译库。",
        "每个进程另做 63/3/65/1/1 token 验证，逐位比较每次 forward 最后 token 的完整词表",
        "logits。正式 decode 比较所有生成 ID，分支比较每次 forward 最后 token 的 logits 摘要。",
        "所有模式、版本及轮次交叉核对输出；不代表所有位置 logits 或公开任务质量验证。",
        "计时包括 Cache 创建、prefill、场景执行和 pending I/O drain，排除加载、独立验证、",
        "模型预热、输出哈希和 cleanup。沿用已有 Triton 磁盘编译缓存，未测冷编译启动。", ""]
    lines.extend(table_section(groups))
    lines.extend(comparison_section(groups))
    lines.extend(resource_section(groups))
    lines.extend(gate_section(groups))
    lines.extend(["", "## 证据与边界", "",
        "GPU peak 含模型与所有池；页表复用命中不是 KV 内容或 token 前缀命中。",
        "共享节约为引用计数推算的 payload 字节，不能当作 RSS 降幅。",
        "SSD 仍是 guest ext4 上的后台 POSIX 向量 I/O，O_DIRECT 不证明冷 NAND。",
        "未测能耗，不把瞬时功率换算成每 token 能耗。新路径继续显式选择。",
        "历史 55 样本保持原始 JSON；分别对照 b9d7852 与新版源码归档核验，不把旧证据绑定到新树。",
        "独立测试后审计再次核对模型、两版源码、原生库与运行器摘要，并封存四份原始报告的 SHA256。",
        "新版源码归档 SHA256：`" + SNAPSHOT_SHA256 + "`。", ""])
    for scenario in ("decode", "branches"):
        for variant in ("hotpath", "b9d7852"):
            name = STEM.format(scenario, variant)
            lines.append(f"- [{name}](../benchmarks/{name})")
    lines.append(f"- [{AUDIT}](../benchmarks/{AUDIT})")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "benchmarks")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/linux-tiered-hotpath-performance.md")
    parser.add_argument("--check-current", action="store_true")
    args = parser.parse_args()
    args.output.write_text(render(args.directory, args.check_current))


if __name__ == "__main__":
    main()
