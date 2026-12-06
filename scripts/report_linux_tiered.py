#!/usr/bin/env python3
"""Regenerate online tiered-cache tables from complete, equivalent raw trials."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import tarfile

ROOT = Path(__file__).resolve().parents[1]
STEM = "linux-tiered-{}-5070-20261206.json"
MODES = {"decode": {"dynamic_gpu", "dynamic_cpu_offload", "paged", "tiered_hot",
                    "tiered_constrained", "tiered_direct"},
         "branches": {"dynamic_gpu", "paged", "tiered_hot", "tiered_constrained", "tiered_direct"}}
SOURCE_SNAPSHOT = ROOT / "benchmarks/sources/tiered-b9d7852.tar.gz"
SOURCE_SNAPSHOT_SHA256 = "80aef11d08459e7d8a1d3d4ebfd55eb1be84cdc46828f5eec491cc1211037d1c"


def finite(value, positive=False):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value < 0 or (positive and value == 0)):
        raise ValueError("Invalid timing, throughput or resource measurement")


def hashes(values, count=None):
    if (not values or (count is not None and len(values) != count)
            or any(not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{64}", v) for v in values)):
        raise ValueError("Missing or invalid SHA256 evidence")


def execution_sources(data):
    # Older macOS archives also fingerprinted AppleDouble metadata sidecars.
    # Preserve those raw digests, but do not treat the binary sidecars as code.
    sources = data["source_sha256"]
    if any(Path(name).is_absolute() or ".." in Path(name).parts for name in sources):
        raise ValueError("Unsafe source evidence path")
    return {name: value for name, value in sources.items() if not Path(name).name.startswith("._")}


def snapshot_sources(path=None, expected_sha256=None):
    """Frozen executed sources, independent of later worktree changes."""
    if path is None:
        path, expected_sha256 = SOURCE_SNAPSHOT, SOURCE_SNAPSHOT_SHA256
    if expected_sha256 is None or hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError("Historical source snapshot digest differs")
    with tarfile.open(path, "r:gz") as archive:
        sources = {}
        for member in archive.getmembers():
            if member.isdir():
                continue
            if (not member.isfile() or Path(member.name).is_absolute()
                    or ".." in Path(member.name).parts or member.name in sources):
                raise ValueError("Unsafe or duplicate historical source entry")
            with archive.extractfile(member) as file:
                sources[member.name] = file.read()
    return sources


def verify_sources(data, historical=True, sources=None):
    """Check old evidence against its archive, or new runs against the tree."""
    frozen = sources if sources is not None else snapshot_sources() if historical else None
    for name, expected in execution_sources(data).items():
        try:
            actual = frozen[name] if frozen is not None else (ROOT / name).read_bytes()
        except (KeyError, OSError) as error:
            raise ValueError(f"Missing executed source: {name}") from error
        if hashlib.sha256(actual).hexdigest() != expected:
            raise ValueError(f"Executed source differs: {name}")


def validate_matrix(data):
    settings = data["settings"]
    trials, scenarios = settings["trials"], settings["scenarios"]
    if type(trials) is not int or trials < 5 or len(scenarios) != 1 or scenarios[0] not in MODES:
        raise ValueError("Require five or more trials of one documented scenario")
    modes = settings["modes"]
    if set(modes) != MODES[scenarios[0]] or len(modes) != len(set(modes)):
        raise ValueError("Missing, duplicate or unsupported benchmark modes")
    expected = {(scenarios[0], 2048, mode, trial) for mode in modes for trial in range(trials)}
    actual = [(r["scenario"], r["context"], r["mode"], r["trial"]) for r in data["runs"]]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Missing or duplicate process samples")
    hashes(list(data["source_sha256"].values()))
    hashes(list(data["model_files_sha256"].values()))
    hashes([data["native_library_sha256"]])
    if not any(name.endswith(".safetensors") for name in data["model_files_sha256"]):
        raise ValueError("Missing real model weight digest")


def validate_sample(row, data):
    if row["environment"] != data["runs"][0]["environment"]:
        raise ValueError("Inconsistent measurement environment")
    finite(row["wall_seconds"], positive=True)
    finite(row["cpu_seconds"])
    for name in ("gpu_initial_allocated_bytes", "gpu_peak_allocated_bytes", "gpu_peak_reserved_bytes"):
        finite(row[name])
    if row["gpu_peak_allocated_bytes"] < row["gpu_initial_allocated_bytes"]:
        raise ValueError("Peak allocation is smaller than the initial allocation")
    for value in row["memory_after"].values():
        finite(value)
    if row["validation"]["all_logits_bitwise_equal"] is not True:
        raise ValueError("Validation did not establish bitwise equality")
    hashes(row["validation"]["logits_sha256"], 5)
    if row["scenario"] == "decode":
        validate_decode(row, data["settings"])
    else:
        hashes(row["logits_sha256"], 4 * data["settings"]["branches"])
        for key, count in (("fork_ms", 4), ("rollback_ms", 12)):
            if len(row[key]) != count:
                raise ValueError("Missing fork or rollback operations")
            for value in row[key]:
                finite(value)
    validate_store(row, data["settings"])


def validate_decode(row, settings):
    count = settings["new_tokens"] - 1
    if (len(row["decode_step_ms"]) != count or len(row["generated_token_ids"]) != 1
            or len(row["generated_token_ids"][0]) != count + 1
            or len(row["ttft_ms_by_session"]) != 1
            or len(row["inter_token_ms_by_session"]) != 1
            or len(row["inter_token_ms_by_session"][0]) != count):
        raise ValueError("Incomplete decode steps or generated outputs")
    finite(row["decode_tokens_per_s"], positive=True)
    for value in (row["decode_step_ms"] + row["ttft_ms_by_session"]
                  + row["inter_token_ms_by_session"][0]):
        finite(value, positive=True)
    seconds = count / row["decode_tokens_per_s"]
    if not sum(row["decode_step_ms"]) / 1000 <= seconds <= row["wall_seconds"]:
        raise ValueError("Decode throughput contradicts recorded timing")


def validate_store(row, settings):
    if not row["mode"].startswith("tiered"):
        return
    stores = row["cache"]["stores"]
    if len(stores) != 1:
        raise ValueError("Require one shared family store")
    store = stores[0]
    for value in store.values():
        if type(value) in (int, float):
            finite(value)
    for measured, budget in (("cpu_pool_bytes", "cpu_mib"), ("io_pool_bytes", "io_mib"),
                             ("peak_workspace_bytes", "workspace_mib"),
                             ("peak_checkpoint_bytes", "checkpoint_mib")):
        if store[measured] > settings[budget] * 2**20:
            raise ValueError("Measured pool exceeds its budget")
    if store["pending_tasks"] or store["io_backend"] != "native" or store["fallback_reason"]:
        raise ValueError("Undrained I/O or unexpected backend fallback")
    if store["direct_io"] != int(row["mode"] == "tiered_direct"):
        raise ValueError("Incorrect direct-I/O mode")
    if row["mode"] != "tiered_hot":
        if store["gpu_pool_bytes"] > settings["gpu_mib"] * 2**20 or store["read_bytes"] <= 0:
            raise ValueError("Invalid constrained GPU budget or absent SSD reads")


def read(path: Path, check_sources: bool, historical=True, sources=None):
    data = json.loads(path.read_text())
    if data["status"] != "complete" or any(row["status"] != "complete" for row in data["runs"]):
        raise ValueError(f"Incomplete or invalid benchmark: {path}")
    required = {"contexts": [2048], "sessions": 1, "new_tokens": 16, "branches": 4,
                "gpu_mib": 32, "cpu_mib": 32, "io_mib": 4, "workspace_mib": 128,
                "checkpoint_mib": 128, "heat_half_life": 8192}
    if (data["model_id"] != "Qwen/Qwen3-0.6B" or data["revision"] !=
            "c1899de289a04d12100db370d81485cdf75e47ca"
            or any(data["settings"].get(k) != v for k, v in required.items())):
        raise ValueError("This report template requires the documented 2K Qwen3 matrix")
    validate_matrix(data)
    known = sources if sources is not None else snapshot_sources()
    expected_sources = {name for name in known if name.startswith("backends/linux/")}
    expected_sources.update("scripts/" + name for name in ("benchmark_linux_inference.py",
                            "benchmark_linux_tiered.py", "build_linux_native.py"))
    if set(execution_sources(data)) != expected_sources:
        raise ValueError("Missing or unexpected executed source coverage")
    groups = defaultdict(list)
    references = {}
    for row in data["runs"]:
        validate_sample(row, data)
        key = (row["scenario"], row["context"])
        signature = (row["validation"]["logits_sha256"],
                     row.get("generated_token_ids", row.get("logits_sha256")))
        if references.setdefault(key, signature) != signature:
            raise ValueError("Raw outputs differ across modes/trials")
        groups[(row["scenario"], row["context"], row["mode"])].append(row)
    for rows in groups.values():
        if len(rows) < 5 or len({row["trial"] for row in rows}) != len(rows):
            raise ValueError("Require at least five distinct process trials per group")
    if check_sources:
        verify_sources(data, historical, sources)
    return data, groups


def io_metric(row, name):
    return sum(store.get(name, 0) for store in row["cache"]["stores"])


def range_cell(values):
    return f"{median(values):.3f} ({min(values):.3f}–{max(values):.3f})"


def before_section(groups):
    lines = ["", "## 保留的组合改动前对照", "",
        "下列初版同样各五轮，所有输出通过验证。它使用相同模型、前缀和主要预算，",
        "但包含短衰减窗口、全表择优和逐页 H2D 等旧实现；这是组合改动前后比较，",
        "不能把差异全部归因于某个内核，也不是单因素显著性实验。初版没有记录原生库二进制 SHA，",
        "保留其构建源文件 SHA；当前正式矩阵另记录实际加载的库摘要。", "",
        "| 场景 / 受限 buffered | 旧版完整秒 | 当前完整秒 | 旧版 GPU 提升页数 | 当前 GPU 提升页数 |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for scenario in ("decode", "branches"):
        path = ROOT / f"benchmarks/linux-tiered-{scenario}-before-admission-5070-20261206.json"
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        old = [r for r in data["runs"] if r["mode"] == "tiered_constrained"]
        current = groups.get((scenario, 2048, "tiered_constrained"), [])
        if data["status"] != "complete" or len(old) != 5 or not current:
            raise ValueError("Missing complete before/after evidence")
        lines.append(f"| {scenario} | {median(r['wall_seconds'] for r in old):.3f} | "
                     f"{median(r['wall_seconds'] for r in current):.3f} | "
                     f"{median(io_metric(r, 'gpu_promotions') for r in old):.0f} | "
                     f"{median(io_metric(r, 'gpu_promotions') for r in current):.0f} |")
    lines.extend(["", "原始负结果保存在 `benchmarks/*before-admission*20261206.json`。",
        "[恢复补丁](../benchmarks/patches/tiered-before-admission.patch)从冻结的 b9d7852 源码归档恢复该旧实现，",
        "可逐文件核对旧报告中实际源码的 SHA256。原始清单另含早期 macOS 归档的 `._*`",
        "AppleDouble 元数据摘要；保留原始 JSON，但这些二进制元数据不作为源码发布或执行。",
        "另有调试中止和失败试跑保留在测试工作目录，未纳入正式五轮。"])
    return lines


def render(reports, check_sources: bool) -> str:
    groups, filenames, identity = {}, [], None
    for path in reports:
        data, values = read(path, check_sources)
        current = (data["kernel"], data["python"], data["runs"][0]["environment"],
                   data["source_sha256"], data["model_files_sha256"], data["native_library_sha256"])
        if identity is not None and identity != current:
            raise ValueError("Reports have different execution, model or environment fingerprints")
        identity = current
        if groups.keys() & values.keys():
            raise ValueError("Duplicate benchmark groups")
        groups.update(values)
        filenames.append(f"[{path.name}](../benchmarks/{path.name})")
    if {(s, mode) for s, _, mode in groups} != {(s, m) for s, modes in MODES.items() for m in modes}:
        raise ValueError("Require both complete decode and branch matrices")
    lines = ["# 在线三层 KV 实测", "",
        "RTX 5070 Laptop 8GB，WSL2 Linux，Qwen/Qwen3-0.6B BF16，Transformers 5.23.0。",
        "模型 revision：`c1899de289a04d12100db370d81485cdf75e47ca`。每组五个独立进程，轮换顺序；",
        "每个进程另用 63/3/65/1/1 token 分块，逐位核对每次 forward 最后一个 token 的完整词表 logits。",
        "正式 decode 核对全部生成 token ID；分支核对每次 forward 最后 token 的词表 logits 摘要。",
        "这些验证不覆盖所有位置 logits 或公开任务质量。",
        "正式计时包含 cache 建立、场景执行及 pending I/O drain；模型加载、验证、预热、",
        "输出哈希和 cleanup 不计入。trace 单独运行，不用于性能统计。", "",
        "| 场景 / context | 模式 | n | 完整秒：中位数 (最小–最大) | decode token/s | GPU peak MiB | CPU 核当量 | 结束 PSS MiB |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for (scenario, context, mode), rows in sorted(groups.items()):
        speed = f"{median(r['decode_tokens_per_s'] for r in rows):.2f}" if scenario == "decode" else "—"
        lines.append(f"| {scenario} / {context} | {mode} | {len(rows)} | "
            f"{range_cell([r['wall_seconds'] for r in rows])} | {speed} | "
            f"{median(r['gpu_peak_allocated_bytes'] for r in rows) / 2**20:.1f} | "
            f"{median(r['cpu_seconds'] / r['wall_seconds'] for r in rows):.2f} | "
            f"{median(r['memory_after']['Pss_bytes'] for r in rows) / 2**20:.1f} |")
    lines.extend(["", "decode 是单会话 2048 token 前缀、16 个输出 token；分支是共享前缀后保留四个分支，",
        "每分支保存 root/A/B，回访 A/B 并执行 probe。分支秒数不能转换成 decode token/s。",
        "GPU peak 包含权重、池、workspace 和快照；PSS 为结束快照，不能当成进程主存峰值。", "",
        "| 场景 | 模式 | GPU 满页驻留命中率 | SSD 读取 MiB | read 调用 | GPU 降级 / 提升页数 | 主机阻塞式 poll 秒 | 共享引用节约 MiB |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for (scenario, _, mode), rows in sorted(groups.items()):
        if mode.startswith("dynamic"):
            continue
        value = lambda name: median(io_metric(r, name) for r in rows)
        migrations = f"{value('gpu_demotions'):.0f} / {value('gpu_promotions'):.0f}" if mode != "paged" else "—"
        wait = f"{value('io_wait_ns') / 1e9:.3f}" if mode != "paged" else "—"
        hits = (f"{median(100 * io_metric(r, 'gpu_hits') / io_metric(r, 'reads') for r in rows):.1f}%"
                if mode != "paged" else "—")
        lines.append(f"| {scenario} | {mode} | {hits} | {value('read_bytes') / 2**20:.1f} | "
                     f"{value('read_calls'):.0f} | {migrations} | "
                     f"{wait} | {value('reference_saved_bytes') / 2**20:.1f} |")
    lines.extend(["", "阻塞式 poll 包含完成处理与校验，不是 GPU stall；— 表示未测量，不能据此宣布达到“GPU 迁移等待下降 30%”。",
        "GPU 满页驻留命中率为 gather 页表查询的 gpu_hits/reads，不含私有尾页，不等同 token 前缀命中率。",
        "payload 池、临时输出和 checkpoint 预算分别计量；Python index 只有基数约束和浅层计量。",
        "`tiered_hot` 按完整前缀配置 GPU 池；受限路径 GPU/CPU 各 32MiB，I/O 池 4MiB，",
        "workspace/checkpoint 各 128MiB，总量不能只用 32MiB 描述。O_DIRECT 仅绕过 guest page cache，",
        "不证明冷 NAND；未使用在线 io_uring 或 GPUDirect。"])
    lines.extend(branch_section(groups))
    lines.extend(["", "## 门槛结论", ""])
    for scenario in ("decode", "branches"):
        baseline = groups.get((scenario, 2048, "dynamic_gpu"))
        hot = groups.get((scenario, 2048, "tiered_hot"))
        paged = groups.get((scenario, 2048, "paged"))
        constrained = groups.get((scenario, 2048, "tiered_constrained"))
        if baseline and hot and paged and constrained:
            mid = lambda rows: median(r["wall_seconds"] for r in rows)
            ratio = mid(hot) / mid(baseline)
            gate = "通过" if ratio <= 1.05 else "未通过"
            lines.append(f"- {scenario}：热页路径完整耗时相对 GPU 原生为 {mid(hot) / mid(baseline):.2f} 倍；"
                         f"5% 快速路径门槛{gate}；同步分页 / 受限三层的完整耗时比为 {mid(paged) / mid(constrained):.2f} 倍。")
    lines.extend(["", "单个 2K 小模型组不能证明 1.2 倍",
        "主矩阵几何平均、两倍有效上下文、生产 P95 或官方得分。vLLM、真实混合 QSA、",
        "第二类硬件与八小时服务长跑均未由这些结果验收。", "",
        "原始样本：" + "、".join(filenames) + "。", "",
        "复现与预算口径见 [在线三层缓存](online-tiered-cache.md)。", ""])
    lines.extend(before_section(groups))
    lines.append("")
    return "\n".join(lines)


def branch_section(groups):
    lines = ["", "## fork 与回滚", "",
        "| 模式 | 每轮 fork 中位数 ms | 每轮 rollback 中位数 ms | 逻辑 fork / rollback 命中数 |",
        "| --- | ---: | ---: | ---: |"]
    for (scenario, _, mode), rows in sorted(groups.items()):
        if scenario != "branches":
            continue
        counts = "—"
        if mode != "dynamic_gpu":
            count = lambda key: median(sum(s[key] for s in r["cache"]["sessions"]) for r in rows)
            counts = f"{count('fork_hits'):.0f} / {count('rollback_hits'):.0f}"
        lines.append(f"| {mode} | {median(median(r['fork_ms']) for r in rows):.3f} | "
                     f"{median(median(r['rollback_ms']) for r in rows):.3f} | {counts} |")
    lines.extend(["", "操作延迟先按每轮取中位数，再对五轮取中位数。逻辑命中是显式句柄复用，",
        "不等于 GPU/CPU 驻留命中或零 I/O。共享引用节约包含 checkpoint 的重复引用，不能当作 RSS 降幅。",
        "本矩阵未覆盖独立请求的自动前缀哈希匹配、服务级并行或最大上下文。"])
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs="+", type=Path, default=[ROOT / "benchmarks" / STEM.format(s)
                                                                               for s in ("decode", "branches")])
    parser.add_argument("--output", type=Path, default=ROOT / "docs/linux-tiered-performance.md")
    parser.add_argument("--check-sources", action="store_true")
    args = parser.parse_args()
    args.output.write_text(render(args.reports, args.check_sources))


if __name__ == "__main__":
    main()
