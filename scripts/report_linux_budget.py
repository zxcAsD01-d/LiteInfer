#!/usr/bin/env python3
"""Audit frozen execution evidence and regenerate budget/SSD performance tables."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median
import tarfile

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "benchmarks/linux-budget-ssd-audit-5070-20261206.json"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archived_sources(audit):
    snapshots = []
    for name, expected in audit["source_archives_sha256"].items():
        path = ROOT / name
        if sha(path) != expected:
            raise ValueError("Source archive differs: " + name)
        with tarfile.open(path, "r:gz") as archive:
            snapshots.append({member.name: hashlib.sha256(archive.extractfile(member).read()).hexdigest()
                              for member in archive.getmembers() if member.isfile()})
    return snapshots


def verify_matrix(data, snapshots):
    if data["status"] != "complete" or not data["executed_sources_unchanged"] or not data["native_library_unchanged"]:
        raise ValueError("Incomplete or drifted benchmark execution")
    if not any(all(frozen.get(name) == expected for name, expected in data["source_sha256"].items())
               for frozen in snapshots):
        raise ValueError("Executed sources do not match an archived version")
    settings = data["settings"]
    if "contexts" in settings:
        expected = {(c, s, t, m) for c in settings["contexts"] for s in settings["sessions"]
                    for t in range(settings["trials"]) for m in settings["modes"]}
        actual = [(r["context"], r["sessions"], r["trial"], r["mode"]) for r in data["runs"]]
    else:
        expected = {(b, n, t, m) for b in settings["block_kib"] for n in settings["batch"]
                    for t in range(settings["trials"]) for m in ("liteinfer", "vllm_fs")}
        actual = [(r["block_kib"], r["batch"], r["trial"], r["mode"]) for r in data["runs"]]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Missing, repeated or unexpected matrix rows")
    if data.get("worker_exit_status_recorded") and any(
            row.get("exit_code") != 0 for row in data["runs"] if row["status"] == "complete"):
        raise ValueError("A completed worker did not record a successful exit")


def load_evidence(audit_path=AUDIT):
    audit = read(audit_path)
    if audit["status"] != "complete" or not audit["post_run_sources_match"]:
        raise ValueError("Post-run audit failed")
    snapshots, reports = archived_sources(audit), {}
    for name, expected in audit["evidence_sha256"].items():
        path = ROOT / name
        if sha(path) != expected:
            raise ValueError("Evidence digest differs: " + name)
        data = read(path)
        if "runs" in data:
            verify_matrix(data, snapshots)
        reports[path.name] = data
    models = [d["model_files_sha256"] for d in reports.values() if "model_files_sha256" in d]
    if models and any(model != models[0] for model in models):
        raise ValueError("Compared model fingerprints differ")
    native = [d["native_library_sha256"] for d in reports.values() if "native_library_sha256" in d]
    if native and any(value != native[0] for value in native):
        raise ValueError("Compared native library fingerprints differ")
    for name, suite in audit["test_suites"].items():
        data = reports[Path(suite["evidence"]).name]
        verify_regression(data, snapshots)
        if suite["status"] != data["status"] or suite["tests_run"] != data["tests_run"]:
            raise ValueError("Test summary differs: " + name)
    return audit, reports


def verify_regression(data, snapshots):
    if (data["status"] != "complete" or data["tests_run"] < 1
            or any(data.get(key) for key in ("skipped", "failures", "errors"))):
        raise ValueError("Regression failed, skipped or did not run")
    if not any(all(frozen.get(name) == expected for name, expected in data["source_sha256"].items())
               for frozen in snapshots):
        raise ValueError("Regression sources do not match an archived version")


def cell(values, digits=2):
    values = list(values)
    if not values:
        return "—"
    return f"{median(values):.{digits}f} [{min(values):.{digits}f}, {max(values):.{digits}f}]"


def references(reports):
    outputs = {}
    for data in reports:
        for row in data.get("runs", []):
            if row["mode"] == "hf_reference" and row["status"] == "complete":
                key = (row["context"], row["sessions"])
                if key in outputs and outputs[key] != row["generated_token_ids"]:
                    raise ValueError("Inconsistent correctness references")
                outputs[key] = row["generated_token_ids"]
    return outputs


def output_verdict(row, refs):
    if row["status"] != "complete":
        return None
    if row["mode"].startswith("vllm"):
        if row["mode"] == "vllm":
            return None  # The native engine is the comparison reference itself.
        history = row.get("history_replay")
        correct = row.get("same_engine_gpu_output_equal")
        if history is not None:
            correct = correct and history["output_equal_to_cold"] and history.get("variants_equal_to_gpu", False)
        return correct
    expected = refs.get((row["context"], row["sessions"]))
    return None if expected is None else expected == row["generated_token_ids"]


def capacity_table(data, refs):
    groups = defaultdict(list)
    for row in data["runs"]:
        groups[(row["context"], row["sessions"], row["mode"])].append(row)
    lines = ["| 上下文 | 会话 | 模式 | 完成/总 | 完成且显存达标 | 输出校验通过 | decode tok/s | TTFT ms | 引擎峰值增量 MiB |",
             "| ---: | ---: | --- | ---: | ---: | ---: | --- | --- | --- |"]
    for (context, sessions, mode), rows in sorted(groups.items()):
        done = [r for r in rows if r["status"] == "complete"]
        passed = sum(r.get("device_budget_pass") is True for r in done)
        verdicts = [output_verdict(r, refs) for r in done]
        correct = sum(v is True for v in verdicts)
        checked = sum(v is not None for v in verdicts)
        correctness = "基线" if mode == "vllm" else f"{correct}/{checked}"
        if mode != "vllm" and checked < len(done):
            correctness += f"；待核验 {len(done) - checked}"
        rate = cell(r["decode_tokens_per_s"] for r in done)
        ttft = cell(ms for r in done for ms in r["ttft_ms_by_session"])
        peak = cell((r["engine_peak_delta_mib"] for r in rows if r.get("engine_peak_delta_mib") is not None), 0)
        lines.append(f"| {context} | {sessions} | {mode} | {len(done)}/{len(rows)} | {passed}/{len(rows)} | "
                     f"{correctness} | {rate} | {ttft} | {peak} |")
    return lines


def error_table(data):
    failures = defaultdict(list)
    for row in data["runs"]:
        if row["status"] != "complete":
            failures[(row["context"], row["sessions"], row["mode"], row["status"])].append(row)
    lines = ["", "| 上下文 | 会话 | 模式 | 状态 | 次数 | 错误摘要 |", "| ---: | ---: | --- | --- | ---: | --- |"]
    for (context, sessions, mode, status), rows in sorted(failures.items()):
        error = rows[0].get("error", "磁盘预检不足" if status == "insufficient_disk" else status)
        error = " ".join(error.split())[:200].replace("|", "/")
        lines.append(f"| {context} | {sessions} | {mode} | {status} | {len(rows)} | {error} |")
    return lines if failures else []


def overhead_table(data):
    groups = defaultdict(list)
    for row in data["runs"]:
        if row["status"] == "complete":
            groups[(row["context"], row["sessions"], row["mode"])].append(row)
    lines = ["", "| 上下文 | 会话 | 模式 | 冷请求 CPU 核当量 | 进程历史 RSS 峰值 MiB | 结束 PSS MiB | torch allocated/reserved 峰值 MiB |",
             "| ---: | ---: | --- | --- | --- | --- | --- |"]
    for (context, sessions, mode), rows in sorted(groups.items()):
        cpu = cell(value / r["wall_seconds"] for r in rows
                   if (value := r.get("cpu_seconds", r.get("cpu_seconds_parent_only"))) is not None)
        memory = [r.get("memory_after", r.get("memory_after_parent_only", {})) for r in rows]
        rss = cell(m["VmHWM_bytes"] / 2**20 for m in memory if "VmHWM_bytes" in m)
        pss = cell(m["Pss_bytes"] / 2**20 for m in memory if "Pss_bytes" in m)
        peaks = [cell(r["torch_memory"][key] / 2**20 for r in rows if "torch_memory" in r)
                 for key in ("peak_allocated_bytes", "peak_reserved_bytes")]
        scope = mode + ("（仅父进程）" if mode.startswith("vllm") else "")
        lines.append(f"| {context} | {sessions} | {scope} | {cpu} | {rss} | {pss} | " + " / ".join(peaks) + " |")
    return lines if groups else []


def history_table(data):
    groups = defaultdict(list)
    for row in data["runs"]:
        groups[row["mode"]].append(row)
    lines = ["| 模式 | 完成/总 | 重访 TTFT ms | 回滚 TTFT ms | 分叉 TTFT ms | 重访/回滚/分叉命中 token 中位数 | 请求窗口 SSD 读 MiB（重访/回滚/分叉） |",
             "| --- | ---: | --- | --- | --- | --- | --- |"]
    for mode, rows in sorted(groups.items()):
        done = [r["history_replay"] for r in rows if r["status"] == "complete"]
        cases = [done, [r["variants"]["rollback"] for r in done], [r["variants"]["fork"] for r in done]]
        times = [cell(ms for r in case for ms in r["ttft_ms_by_session"]) for case in cases]
        hits = "/".join(str(round(median(sum(r["num_cached_tokens"]) for r in case))) if case else "—" for case in cases)
        reads = "/".join(cell(value / 2**20 for r in case
                               if (value := history_read_bytes(r)) is not None) for case in cases)
        lines.append(f"| {mode} | {len(done)}/{len(rows)} | " + " | ".join(times) + f" | {hits} | {reads} |")
    return lines


def counter(row, suffix, secondary=True):
    return sum(m.get("value", 0) for m in row["cache_metrics_final"] if m["name"].endswith(suffix)
               and (not secondary or m.get("labels", {}).get("tier", "").startswith("1:")))


def history_read_bytes(case):
    if "cache_metrics_before" not in case:
        return None
    before = counter({"cache_metrics_final": case["cache_metrics_before"]}, "tiering_read_bytes")
    after = counter({"cache_metrics_final": case["cache_metrics"]}, "tiering_read_bytes")
    if after < before:
        raise ValueError("History SSD counters reset during a request")
    return after - before


def disk_table(data):
    lines = ["", "| 模式 | SSD 累计查询/命中 | SSD 累计读/写 MiB | promotion 分配失败 |",
             "| --- | --- | --- | ---: |"]
    for mode in ("vllm_fs", "vllm_ssd"):
        rows = [r for r in data["runs"] if r["mode"] == mode and r["status"] == "complete"]
        vals = [cell((counter(r, suffix) / scale for r in rows), digits) for suffix, scale, digits in (
            ("tiering_chunk_queries", 1, 0), ("tiering_chunk_hits", 1, 0),
            ("tiering_read_bytes", 2**20, 1), ("tiering_write_bytes", 2**20, 1))]
        failed = cell((counter(r, "tiering_promotion_allocation_failures", False) for r in rows), 0)
        lines.append(f"| {mode} | {vals[0]} / {vals[1]} | {vals[2]} / {vals[3]} | {failed} |")
    return lines


def storage_table(data):
    groups = defaultdict(list)
    for row in data["runs"]:
        groups[(row["block_kib"], row["batch"], row["mode"])].append(row)
    lines = ["| 块 KiB | 批量 | 模式 | 校验通过/总 | 读 MiB/s | 写 MiB/s | 索引 ns/key |",
             "| ---: | ---: | --- | ---: | --- | --- | --- |"]
    for (size, batch, mode), rows in sorted(groups.items()):
        done = [r for r in rows if r["status"] == "complete" and r["all_bytes_crc_equal"]]
        rates = [cell(r["payload_bytes"] / r[operation]["seconds"] / 2**20 for r in done) for operation in ("read", "write")]
        lookup = cell((r["lookup_ns_per_key"] for r in done), 0)
        lines.append(f"| {size} | {batch} | {mode} | {len(done)}/{len(rows)} | {rates[0]} | {rates[1]} | {lookup} |")
    return lines


def dynamic_table(data):
    groups = defaultdict(list)
    for row in data["runs"]:
        if row["mode"] == "tiered_dynamic" and row["status"] == "complete":
            groups[(row["context"], row["sessions"])].extend(row["resize_events"])
    lines = ["", "| 上下文 | 会话 | 切换次数 | 切换暂停 ms | 归零时实际释放 MiB | 归零后 torch allocated MiB |",
             "| ---: | ---: | ---: | --- | --- | --- |"]
    for (context, sessions), events in sorted(groups.items()):
        zeros = [e["after"]["allocated_bytes"] / 2**20 for e in events if e["family_pool_total_mib"] == 0]
        freed = [(e["before"]["allocated_bytes"] - e["after"]["allocated_bytes"]) / 2**20
                 for e in events if e["family_pool_total_mib"] == 0]
        lines.append(f"| {context} | {sessions} | {len(events)} | {cell(e['wall_ms'] for e in events)} | {cell(freed)} | {cell(zeros)} |")
    return lines


def render(audit, reports):
    refs = references(reports.values())
    lines = ["# Linux 2GiB 预算、历史 KV 与 SSD 实测", "", "日期：2026-12-06。中位数 [最小值, 最大值]；失败、超额及资源预检拒绝均保留。",
        "", "RTX 5070 Laptop / WSL2，固定 Qwen3-0.6B BF16 权重。不是 QSA、DeepInfer 或裸机 SSD 验收。",
        "2GiB 目标包含权重、KV、工作区及驱动分配。50ms 整卡采样减去每轮空闲基线，可能漏尖峰；软件预算并非硬隔离。",
        "吞吐保留所有完成样本，超额样本不能作为 2GiB 达标或合规提升结论。HF 多会话为串行 round-robin，vLLM 使用原生调度。",
        "", "## 回归与正确性", ""]
    lines += [f"- {name}：{suite['tests_run']} 项，{suite['status']}。" for name, suite in audit["test_suites"].items()]
    lines += ["", "固定合成重复文本、贪心生成 8 token；只验证这些生成 token，不代表真实 agent 分布、公开任务质量或长期稳定性。",
              "旧矩阵成功样本未单独保存 worker 退出码，不能独立核验退出阶段；新版测试器保存退出码，非零退出即使打印成功也判为 worker_error。退出码探针与旧性能矩阵分组展示。",
              "模型先用原生 Cache 做 16 token 预热。模型加载和 vLLM 引擎初始化不计请求墙钟；HF 缓存池创建计入 TTFT、关闭不计入。首次 JIT 可能计入，编译缓存未逐轮清空，不能视为纯冷启动或严格稳定态。",
              "TTFT 合并同组全部会话及轮次，吞吐按独立进程统计；多会话单轮范围不是重复试验置信区间。",
              "HF 大预算参考逐会话顺序运行，仅校验输出，不是 2GiB 性能/并发对照。vLLM 的 CPU/PSS 只包含父进程，不代表完整引擎开销；本轮未测能耗。",
              "CPU 核当量为冷请求 CPU 秒/墙钟秒。RSS 历史峰值包括初始化；PSS 为结束快照，HF 此时已关闭缓存，不能视作活跃缓存峰值。",
              "原生 FS tier 未配置容量淘汰上限，SSD 配置值只约束 LiteInfer；本轮短生命周期负载不能证明等容量长期保留能力。",
              "真实引擎 FS 为 4 读线程加 4 写线程，LiteInfer 为 4 个共享 I/O worker；存储微基准则使用等深度 worker、分开的读写阶段。"]
    for name, data in reports.items():
        settings = data.get("settings", {})
        if "contexts" not in settings or "hf_reference" in settings["modes"]:
            continue
        lines += ["", "## " + name, "", f"GPU {settings['budget_mib']}MiB；CPU 层 {settings['cpu_mib']}MiB；SSD 配置 {settings['disk_mib']}MiB；预留 {settings['headroom_mib']}MiB。", ""]
        lines += [f"HF force GQA：{settings.get('hf_force_gqa', False)}；vLLM attention：{settings.get('vllm_attention_backend', 'auto')}；显式 vLLM KV 池 MiB：{settings.get('vllm_kv_mib')}；FlashInfer 工作区配置 MiB：{settings.get('vllm_workspace_mib')}。", ""]
        lines += capacity_table(data, refs) + error_table(data)
        lines += overhead_table(data)
        if settings["history_churn"]:
            lines += ["", "每类历史请求前插入其他请求制造淘汰压力。命中 token 可能来自 GPU/CPU/SSD，不直接等同 SSD 命中。", ""]
            lines += history_table(data) + disk_table(data)
            lines += ["", "SSD 指标是整个冷请求、淘汰压力及历史请求的累计值，不是一次目标请求的独占迁移量。"]
            lines += ["请求窗口 SSD 读列取淘汰压力结束后、目标请求前后的计数差；旧采样未记录前快照时显示 —。后台任务可能重叠，不能将累计命中数归给单次回滚。"]
        if "tiered_dynamic" in settings["modes"]:
            lines += dynamic_table(data)
            budgets = "→".join(str(value) for value in settings["resize_mib"])
            lines += ["", f"动态模式在同一生命周期切换 GPU 页池 {budgets}MiB。decode 包含切换停顿，不能与稳定预算吞吐混同。缩容先下沉全部 GPU 页并同步，再释放旧池并分配新池。"]
    for name, data in reports.items():
        if "block_kib" in data.get("settings", {}):
            lines += ["", "## " + name, "", data["scope"], ""] + storage_table(data)
    lines += ["", "## 结论边界", "", "不能宣称所有场景快于 vLLM，也不能将显存不足时可完成推理换算为吞吐提升百分比。",
        "SSD 微基准的索引优势不等同端到端 TTFT 收益。原生 FS 无 LiteInfer 的应用层 CRC32，校验开销必须保留。",
        "DeepInfer 锁定版本不包含完整生产 KV 管理组件，当前未部署对等 3FS 集群，没有超越 DeepInfer KV + 3FS 的实测结论。",
        "尚未验收：跨重启持久化、多引擎共享、第二真实模型、QSA 混合状态、国产硬件/NVLINK、完整进程树开销及长期服务稳定性。",
        "", "## 审计", "", "原始数据及源码归档摘要见 benchmarks/linux-budget-ssd-audit-5070-20261206.json。本表由 scripts/report_linux_budget.py 校验摘要、覆盖及执行源码后生成。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/linux-budget-ssd-performance.md")
    parser.add_argument("--audit", type=Path, default=AUDIT)
    args = parser.parse_args()
    audit, reports = load_evidence(args.audit)
    args.output.write_text(render(audit, reports))
    print(args.output.relative_to(ROOT))


if __name__ == "__main__":
    main()
