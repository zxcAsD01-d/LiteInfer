#!/usr/bin/env python3
"""Regenerate the paired native CRC report from archived-source evidence."""
import hashlib
import json
from pathlib import Path
import statistics
import tarfile

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"


def median(values):
    return statistics.median(values)


def checked_sources(report, members):
    for name, expected in report["source_sha256"].items():
        if name not in members or hashlib.sha256(members[name]).hexdigest() != expected:
            raise RuntimeError(f"Source archive mismatch: {name}")
    if not report.get("executed_sources_unchanged", True):
        raise RuntimeError("Executed source drift")
    if not report.get("native_library_unchanged", True):
        raise RuntimeError("Native library drift")


def load_cohort(name):
    cohort = json.loads((BENCH / name).read_text())
    archive = BENCH / cohort["source_archive"]
    if hashlib.sha256(archive.read_bytes()).hexdigest() != cohort["source_archive_sha256"]:
        raise RuntimeError("Source archive SHA differs")
    with tarfile.open(archive) as source:
        members = {m.name: source.extractfile(m).read() for m in source if m.isfile()}
    if "pipeline" in cohort:
        checked_sources(cohort["pipeline"], members)
    for field in ("regression", "contract", "recovery"):
        if field in cohort:
            checked_sources(cohort[field], members)
    identities = set()
    reference = cohort["captures"][0]["report"]
    for capture in cohort["captures"]:
        report = capture["report"]
        checked_sources(report, members)
        for field in ("source_sha256", "native_library_sha256", "model_files_sha256"):
            if report[field] != reference[field]:
                raise RuntimeError(f"Inconsistent engine cohort: {field}")
        for field, value in report["settings"].items():
            if field not in ("modes", "ssd_checksum_backend", "idle_baseline_mib") and \
                    value != reference["settings"][field]:
                raise RuntimeError(f"Mismatched engine configuration: {field}")
        identity = (capture["trial"], capture["mode"], capture["checksum_backend"])
        if identity in identities:
            raise RuntimeError(f"Duplicate capture: {identity}")
        identities.add(identity)
    expected = {(trial, mode, crc) for trial in range(3) for mode, crc in cohort["matrix"]}
    if identities != expected:
        raise RuntimeError("Missing or unexpected paired engine capture")
    if "native" in cohort and cohort["native"]["native_sha256"] != reference["native_library_sha256"]:
        raise RuntimeError("Native audit does not match executed engine library")
    if "pipeline" in cohort and cohort["pipeline"]["native_library_sha256"] != reference["native_library_sha256"]:
        raise RuntimeError("Storage and engine ablations used different native libraries")
    return cohort


def engine_rows(cohort, mode, crc):
    return [capture["report"]["runs"][0] for capture in cohort["captures"]
            if capture["mode"] == mode and capture["checksum_backend"] == crc]


def variant(row, name):
    history = row["history_replay"]
    return history if name == "repeat" else history["variants"][name]


def successful(row):
    return row["status"] == "complete" and row.get("exit_code") == 0


def metrics_delta(request, fragment, field="value"):
    def total(metrics):
        return sum(m.get(field, 0) for m in metrics if fragment in m["name"])
    return total(request["cache_metrics"]) - total(request["cache_metrics_before"])


def engine_table(cohort):
    lines = ["| 模式 | 成功/预算通过 | 重访 TTFT ms | 回滚 TTFT ms | 分叉 TTFT ms |",
             "|---|---:|---:|---:|---:|"]
    for mode, crc in cohort["matrix"]:
        rows = engine_rows(cohort, mode, crc)
        passed = [r for r in rows if successful(r)]
        label = mode + (f" / {crc} CRC" if mode == "vllm_ssd" else "")
        times = [f"{median(variant(r, case)['ttft_ms_by_session'][0] for r in passed):.2f}"
                 if passed else "—" for case in ("repeat", "rollback", "fork")]
        budgets = sum(r.get("device_budget_pass") is True for r in passed)
        lines.append(f"| {label} | {len(passed)}/{budgets}（共 {len(rows)}） | " + " | ".join(times) + " |")
    return lines


def paired_budget_table(cohort):
    by_trial = {}
    for capture in cohort["captures"]:
        row = capture["report"]["runs"][0]
        if capture["mode"] == "vllm_ssd" and successful(row) and row["device_budget_pass"]:
            by_trial.setdefault(capture["trial"], {})[capture["checksum_backend"]] = row
    pairs = [pair for pair in by_trial.values() if "python" in pair and "native" in pair]
    lines = [f"仅比较同轮两条路径都成功且预算通过的 {len(pairs)} 对样本；样本较少，不作显著性结论。", "",
             "| 窗口 | 旧路径 ms | C/libdeflate ms | TTFT 减少 |", "|---|---:|---:|---:|"]
    for case in ("repeat", "rollback", "fork"):
        values = [median(variant(pair[crc], case)["ttft_ms_by_session"][0] for pair in pairs)
                  for crc in ("python", "native")] if pairs else []
        lines.append(f"| {case} | {values[0]:.2f} | {values[1]:.2f} | {1-values[1]/values[0]:.1%} |"
                     if values else f"| {case} | — | — | — |")
    return lines


def pipeline_table(cohort):
    lines = ["| batch | 轮询 | CRC 路径 | 读墙钟 ms | 读 CPU ms | I/O 累加 ms | CRC 累加 ms |",
             "|---:|---|---|---:|---:|---:|---:|"]
    data = cohort["pipeline"]["runs"]
    identities = {(r["batch"], r["polling"], r["checksum_backend"], r["trial"]) for r in data}
    expected = {(batch, polling, backend, trial) for batch in (1, 32)
                for polling in ("yield", "busy") for backend in ("python", "native")
                for trial in range(5)}
    if len(data) != len(expected) or identities != expected:
        raise RuntimeError("Missing or duplicate storage ablation trials")
    if cohort["pipeline"]["status"] != "complete" or any(
            r["status"] != "complete" or not r["all_bytes_crc_equal"] for r in data):
        raise RuntimeError("Storage ablation failed or returned incorrect bytes")
    for batch in (1, 32):
        for polling in ("yield", "busy"):
            for backend in ("python", "native"):
                rows = [r for r in data if r["batch"] == batch and r["polling"] == polling
                        and r["checksum_backend"] == backend and r["status"] == "complete"]
                if len(rows) != 5:
                    raise RuntimeError("Missing successful pipeline trials; inspect raw failures")
                values = [median(r[operation][metric] / 1e6 for r in rows)
                          for operation, metric in (("read", "wall_ns"), ("read", "cpu_ns"),
                                                    ("stats", "read_io_ns"), ("stats", "read_checksum_ns"))]
                lines.append(f"| {batch} | {polling} | {backend} | " +
                             " | ".join(f"{value:.2f}" for value in values) + " |")
    return lines


def validate_outputs(cohort, reference=None):
    references = [r for r in engine_rows(cohort, "vllm", "python") if successful(r)]
    reference = references[0] if references else reference
    if reference is None:
        raise RuntimeError("No successful native output reference")
    reports = [capture["report"] for capture in cohort["captures"]]
    if "recovery" in cohort:
        reports.append(cohort["recovery"])
    for report in reports:
        rows = report["runs"]
        if len(rows) != 1:
            raise RuntimeError("Each independent capture must contain exactly one engine")
        row = rows[0]
        if not successful(row):
            continue
        if row["generated_token_ids"] != reference["generated_token_ids"]:
            raise RuntimeError("Cold output mismatch")
        for case in ("repeat", "rollback", "fork"):
            if variant(row, case)["generated_token_ids"] != variant(reference, case)["generated_token_ids"]:
                raise RuntimeError(f"History output mismatch: {case}")


def trace_request(events, begin, end):
    jobs = [e for e in events if e["kind"] == "submit_load" and begin <= e["started_ns"] < end]
    transfers, gaps = [], []
    for job in jobs:
        transfer = next(e for e in events if e["kind"] == "transfer" and not e["write"]
                        and e["future_id"] == job["future_id"] and e["started_ns"] >= job["started_ns"])
        finish = next(e for e in events if e["kind"] == "finish" and not e["write"]
                      and e["job_id"] == job["job_id"])
        transfers.append(transfer)
        gaps.append((finish["record_ns"] - transfer["finished_ns"]) / 1e6)
    if not jobs:
        raise RuntimeError("A successful diagnostic target did not restore SSD KV")
    return ["/".join(str(e["blocks"]) for e in jobs),
            f"{sum(t['result']['io_ns'] for t in transfers) / 1e6:.2f}",
            f"{sum(t['result']['checksum_ns'] for t in transfers) / 1e6:.2f}",
            f"{max(gaps):.2f}"]


def validate_final_audit(fast, pinned):
    audit = fast["post_run"]
    if audit["status"] != "complete" or any(not audit[key] for key in (
            "source_unchanged", "native_unchanged", "initial_zlib_library_preserved",
            "model_unchanged", "recovery_successful", "recovery_budget_pass")):
        raise RuntimeError("Final source, native, model or recovery audit failed")
    if any(audit[key] for key in ("changed_sources", "changed_model_files", "framework_record_failures")):
        raise RuntimeError("Final audit found source or installed-framework drift")
    recovery = pinned["recovery"]
    if audit["recovery_native_sha256"] != recovery["native_library_sha256"] or \
            recovery["native_library_sha256"] != fast["native"]["native_sha256"]:
        raise RuntimeError("Recovery did not use the audited native library")
    if recovery["settings"]["ssd_checksum_backend"] != "auto" or \
            recovery["settings"]["vllm_wsl_pin_memory"] is not False:
        raise RuntimeError("Recovery used different checksum or pinning settings")
    row = recovery["runs"][0]
    if not successful(row) or row["device_budget_pass"] is not True:
        raise RuntimeError("Recovery engine failed or exceeded its budget")


def diagnostic_table(pinned, reference):
    data = json.loads((BENCH / "linux-c-crc-diagnostic-5070-20261206.json").read_text())
    archive = BENCH / data["hook_archive"]
    if hashlib.sha256(archive.read_bytes()).hexdigest() != data["hook_archive_sha256"]:
        raise RuntimeError("Diagnostic hook archive SHA differs")
    with tarfile.open(archive) as source:
        hook_sha = hashlib.sha256(source.extractfile("sitecustomize.py").read()).hexdigest()
    with tarfile.open(BENCH / pinned["source_archive"]) as source:
        members = {m.name: source.extractfile(m).read() for m in source if m.isfile()}
    lines = ["| pin | CRC | 窗口 | 每任务块数 | I/O 累加 ms | CRC 累加 ms | 最大完成通知间隔 ms |",
             "|---|---|---|---|---:|---:|---:|"]
    for capture in data["captures"]:
        checked_sources(capture["report"], members)
        events = sorted(capture["events"], key=lambda e: e["record_ns"])
        installed = [e for e in events if e["kind"] == "installed"]
        if not installed or any(e["hook_sha256"] != hook_sha for e in installed):
            raise RuntimeError("Diagnostic hook source does not match executed code")
        row = capture["report"]["runs"][0]
        label = f"| {int(capture['pin_memory'])} | {capture['checksum_backend']}"
        if not successful(row):
            lines.append(label + f" | {row['status']} | — | — | — | — |")
            continue
        if row["generated_token_ids"] != reference["generated_token_ids"]:
            raise RuntimeError("Diagnostic cold output mismatch")
        for case in ("repeat", "rollback", "fork"):
            if variant(row, case)["generated_token_ids"] != variant(reference, case)["generated_token_ids"]:
                raise RuntimeError("Diagnostic history output mismatch")
        snapshots = {e["index"]: e["record_ns"] for e in events if e["kind"] == "snapshot"}
        for case, index in (("repeat", 1), ("rollback", 3), ("fork", 5)):
            values = trace_request(events, snapshots[index], snapshots[index + 1])
            lines.append(label + f" | {case} | " + " | ".join(values) + " |")
    return lines


def main():
    zlib = load_cohort("linux-c-crc-zlib-5070-20261206.json")
    fast = load_cohort("linux-c-crc-fast-5070-20261206.json")
    pinned = load_cohort("linux-c-crc-pinned-5070-20261206.json")
    validate_final_audit(fast, pinned)
    reference = next(r for r in engine_rows(fast, "vllm", "python") if successful(r))
    for cohort in (zlib, fast, pinned):
        validate_outputs(cohort, reference)
    regression = fast["regression"]
    if regression["status"] != "complete" or any(regression[key] for key in ("errors", "failures", "skipped")):
        raise RuntimeError("Full regression failed or skipped tests")
    contract = fast["contract"]
    if contract["status"] != "complete" or any(contract[key] for key in ("errors", "failures", "skipped")):
        raise RuntimeError("Pinned vLLM contract failed or skipped tests")
    lines = ["# Linux SSD KV：C 校验与调度优化", "",
             "独立 worker，RTX 5070 Laptop / WSL2；Qwen3-0.6B BF16，2048 token 输入、8 token 输出。",
             "总显存增量目标 2048MiB，GPU KV 256MiB，CPU 缓存 384MiB，FlashInfer 工作区配置 64MiB。",
             "每个引擎三轮，顺序交替；每次请求前通过四次真实请求淘汰旧前缀。下表均为中位数。", "",
             "## 为什么曾经接近慢一倍", "",
             "1. 恢复的不是 token 文本，而是所有相关层的 KV：本组重访/回滚/分叉分别回读 224/112/168MiB。",
             "   0.6B 模型短前缀的重算很快；恢复必须支付 SSD→CPU、校验、CPU→GPU 和框架晋升/调度成本。",
             "   不能将全部 TTFT 差额归因于 Python，也不能把存储命中等同于延迟收益。",
             "2. 普通 zlib 对 224MiB 大批次约需 51–53ms。原路径在批量 C I/O 返回 Python 后，逐块调用 zlib；",
             "   在紧密轮询压力下，反复取得 GIL 会进一步放大耗时。busy/yield 消融证明这一机制存在，",
             "   但它不是实际引擎 GIL 占比的直接测量。C 融合＋libdeflate 同时减少语言边界往返和 CRC 成本。",
             "3. 外部 offload 连接器本身也有块跟踪、传输和调度成本。本轮加入仅 CPU offload 的独立控制组；",
             "   其结果与 SSD 组分别列出，避免把框架集成开销误当作 SSD 介质带宽不足。", "",
             "恢复路径：常驻哈希命中 → CPU 块租约 → 有界 worker 队列 → C 读写＋IEEE CRC32 → 完成/校验 → 框架晋升至 GPU。", "",
             "## 第一阶段：普通 zlib 的 C 融合消融", "", *engine_table(zlib), "",
             "保留这组负结果；合并 C 调用本身不构成真实推理性能提升证据。", "",
             "## 第二阶段：libdeflate IEEE CRC32", "", *engine_table(fast), "",
             "表格不丢弃成功但超预算的样本，TTFT 是全部成功样本的中位数；预算通过数单列，不能将超预算结果用于 2GiB 优势主张。", "",
             "### 预算合格的成对结果", "", *paired_budget_table(fast), "",
             "## 第三阶段：显式开启 WSL2 pinned memory", "",
             "所有模式统一配置 --vllm-wsl-pin-memory，在导入 vLLM 前设置其公开开关 VLLM_WSL2_ENABLE_PIN_MEMORY=1。",
             "这是兼容性试验，不是默认设置；本机诊断中的 Python/native 两条路径均出现 CUDA illegal memory access，失败完整保留。",
             "不将开关收益计为 C 收益，也不修改框架源码。", "",
             *engine_table(pinned), "",
             "## 存储阶段分解", "",
             "每轮 32 块、每块 7MiB，总计 224MiB；每种组合五轮。相同 O_DIRECT、队列深度 8、四 worker。",
             "busy 是故意制造的紧密 Python 轮询；yield 在未完成时休眠 100µs，不代表真实引擎调度频率。",
             "阶段时间为 worker 累加值，不能直接相加解释请求墙钟。Python 路径的 I/O/CRC 计时包含重新获得 GIL 的等待；",
             "C 路径在原生内部计时，另有 bridge_ns 记录绑定与调度余量，不能把它全当作纯 GIL 时间。", "",
             "### zlib", "", *pipeline_table(zlib), "", "### libdeflate", "", *pipeline_table(fast), "",
             "## SSD 真实回读与恢复链路", "",
             "| 目标窗口 | 旧 CRC 读 MiB | 新 CRC 读 MiB | 旧晋升 ms | 新晋升 ms |", "|---|---:|---:|---:|---:|"]
    for case in ("repeat", "rollback", "fork"):
        values = []
        for metric, field, scale in (("tiering_read_bytes", "value", 2**20),
                                      ("promotion_latency_seconds", "sum", 0.001)):
            for crc in ("python", "native"):
                rows = engine_rows(fast, "vllm_ssd", crc)
                values.append(median(metrics_delta(variant(r, case), metric, field) / scale for r in rows))
        lines.append(f"| {case} | " + " | ".join(f"{value:.2f}" for value in values) + " |")
    lines += ["", "## 正确性与解释边界", "",
              f"- 完整 Linux/CUDA 回归：{regression['tests_run']} 项，零失败、零跳过；vLLM 契约 {contract['tests_run']} 项通过。",
              "- 所有成功样本的冷请求、重访、回滚和分叉输出逐 token 对照原生 vLLM；存储消融额外对照 Python zlib 的全量 CRC。",
              "- 保留全部捕获、退出码、超时及失败；JSON complete 表示收集完成，不等于每项性能门槛通过。",
              "- 显存为 50ms 整卡采样减空闲基线，可能漏尖峰，不是硬隔离；CPU 数据不覆盖完整进程树。",
              "- 原生 FS 为 4 读＋4 写线程且没有等价容量淘汰上限；LiteInfer 四个共享 worker，默认启用 CRC32。",
              "- 仅同一引擎内的历史前缀恢复；没有跨重启持久化、真实 Agent 长跑或 DeepInfer KV＋3FS 对等实测。",
              "- 本组使用 Qwen3-0.6B 常规 attention；不能外推为 Qwen4/QSA 等混合架构的性能结论。",
              "- auto 只在可用 libdeflate 时启用 C 校验；普通 zlib 继续用旧路径，native 可显式用于消融。", "",
              "- 首次完整回归因构建未启用既有 liburing 而有一项跳过，按失败保留；随后使用已有依赖重建，完整回归零跳过。", "",
              "- pinned 失败试验后，以 auto CRC、显式关闭 WSL2 pinning 再运行真实引擎恢复探针；结果保存在 pinned 证据的 recovery 字段。", "",
              "## 证据", "",
              "所有表格从以下 JSON 和其绑定的源码归档重新生成；不覆盖此前性能表或原始样本。", "",
              "- benchmarks/linux-c-crc-zlib-5070-20261206.json",
              "- benchmarks/linux-c-crc-fast-5070-20261206.json", ""]
    lines.insert(-1, "- benchmarks/linux-c-crc-pinned-5070-20261206.json")
    lines += ["", "## 独立插桩诊断", "",
              "诊断逐事件追加 JSON 到同一文件系统，会扰动 I/O 与调度；重访窗口明显慢于正式矩阵。",
              "只用于确认实际任务分段、CRC 路径与完成通知，不用于计算正式 TTFT 或速度提升比例。",
              "下面时间仍是 worker 累加值，不是可直接相加的请求阶段耗时。", "", *diagnostic_table(pinned, reference), "",
              "原始事件、失败、hook 源码摘要及请求窗口保存在 benchmarks/linux-c-crc-diagnostic-5070-20261206.json。", ""]
    (ROOT / "docs/linux-c-crc-performance.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
