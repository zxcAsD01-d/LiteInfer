#!/usr/bin/env python3
"""Independent-process total-device-budget and live-pool-resize experiments."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback

from benchmark_linux_inference import (ROOT, decode, digest, forward, input_tokens,
                                       load_model, memory_snapshot, prefill, save, warmup)


def snapshot():
    import torch
    torch.cuda.synchronize()
    return {"allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def limits(job):
    from liteinfer_linux.cache_config import TieredCacheConfig
    sessions = job["sessions"]
    return TieredCacheConfig(Path(job["scratch"]),
        gpu_bytes=job["pool_mib"] * 2**20 // sessions,
        cpu_bytes=job["cpu_mib"] * 2**20 // sessions,
        io_bytes=4 * 2**20, disk_bytes=job["disk_mib"] * 2**20 // sessions,
        workspace_bytes=256 * 2**20, checkpoint_bytes=8 * 2**20,
        max_tokens=job["context"] + job["new_tokens"] + 16, max_branches=4,
        io_backend="native", native_library=Path(job["native_library"]))


def make_cache(model, job):
    from transformers.cache_utils import DynamicCache
    from liteinfer_linux.cache_config import CacheScope
    from liteinfer_linux.tiered_cache import TieredCache
    if job["mode"] in ("hf_gpu", "hf_reference"):
        return DynamicCache(config=model.config)
    return TieredCache(model.config, limits(job), CacheScope(job["revision"]), dtype=model.dtype)


def resize(caches, mib):
    before = snapshot()
    started = time.perf_counter()
    events = [cache.resize_gpu_budget(mib * 2**20 // len(caches)) for cache in caches]
    return {"family_pool_total_mib": mib, "before": before,
            "after": snapshot(), "events": events,
            "wall_ms": (time.perf_counter() - started) * 1000}


def hf_scenario(model, tokenizer, job):
    import torch
    caches, changes = [], []
    inputs = [input_tokens(tokenizer, job["context"], index) for index in range(job["sessions"])]
    started, cpu = time.perf_counter(), time.process_time()
    try:
        for _ in inputs:
            caches.append(make_cache(model, job))
        current, first = prefill(model, inputs, caches, job["prefill_chunk"], started)
        at_prefill = snapshot()
        if job["mode"] == "tiered_dynamic":
            durations, generated = [], [[token.item()] for token in current]
            decode_started = time.perf_counter()
            for step in range(job["new_tokens"] - 1):
                if step < len(job["resize_mib"]):
                    changes.append(resize(caches, job["resize_mib"][step]))
                ids, latency, _, seconds = decode(model, current, caches, 2,
                    [time.perf_counter()] * len(caches))
                current = [torch.tensor([[row[-1]]], device="cuda") for row in ids]
                for output, row in zip(generated, ids):
                    output.append(row[-1])
                durations.extend(latency)
            seconds = time.perf_counter() - decode_started
        else:
            generated, durations, _, seconds = decode(model, current, caches,
                job["new_tokens"], [started + ms / 1000 for ms in first])
        for cache in caches:
            if hasattr(cache, "store"):
                cache.store.drain()
        return {"wall_seconds": time.perf_counter() - started,
                "cpu_seconds": time.process_time() - cpu, "ttft_ms_by_session": first,
                "decode_tokens_per_s": (job["new_tokens"] - 1) * len(caches) / seconds,
                "decode_step_ms": durations, "generated_token_ids": generated,
                "after_prefill": at_prefill, "resize_events": changes,
                "cache": [cache.stats() for cache in caches if hasattr(cache, "stats")]}
    finally:
        for cache in caches:
            if hasattr(cache, "close"):
                cache.close()


def hf_worker(job):
    os.environ["TRANSFORMERS_SDPA_FORCE_GQA"] = "1" if job.get("hf_force_gqa", False) else "0"
    import torch
    import transformers
    torch.cuda.init()
    cap = job["budget_mib"] - job["headroom_mib"]
    torch.cuda.set_per_process_memory_fraction(cap * 2**20 / torch.cuda.get_device_properties(0).total_memory)
    model, tokenizer = load_model(job)
    hook = model.register_forward_hook(park_forward, with_kwargs=True) if \
        job["sessions"] > 1 and job["park_between_sessions"] else None
    try:
        with torch.inference_mode():
            warmup(model)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            before = memory_snapshot()
            result = hf_reference(model, tokenizer, job) if job["mode"] == "hf_reference" else \
                hf_scenario(model, tokenizer, job)
    finally:
        if hook is not None:
            hook.remove()
    return {**result, "memory_before": before, "memory_after": memory_snapshot(),
            "torch_memory": snapshot(), "torch_allocator_limit_mib": cap,
            "environment": {"torch": torch.__version__, "transformers": transformers.__version__,
                            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}}


def park_forward(model, args, kwargs, output):
    cache = kwargs.get("past_key_values")
    if hasattr(cache, "release_workspace"):
        cache.release_workspace()


def hf_reference(model, tokenizer, job):
    import torch
    outputs = []
    started = time.perf_counter()
    for index in range(job["sessions"]):
        cache = make_cache(model, job)
        inputs = [input_tokens(tokenizer, job["context"], index)]
        current, first = prefill(model, inputs, [cache], job["prefill_chunk"], time.perf_counter())
        ids, _, _, _ = decode(model, current, [cache], job["new_tokens"], [time.perf_counter()])
        outputs.extend(ids)
        del cache, inputs, current
        torch.cuda.empty_cache()
    return {"generated_token_ids": outputs, "wall_seconds": time.perf_counter() - started,
            "reference_scope": "Sequential independent GPU sessions, larger budget; correctness only, "
                               "not a throughput or concurrency baseline."}


def worker(job):
    started = time.perf_counter()
    try:
        if job["mode"].startswith("vllm"):
            from benchmark_vllm_budget import measure
            result = measure(job)
        else:
            result = hf_worker(job)
        return {"status": "complete", **result}
    except Exception as error:
        result = {"status": "error", "exception": type(error).__name__, "error": str(error),
                  "traceback": traceback.format_exc(), "elapsed_seconds": time.perf_counter() - started}
        if "torch" in sys.modules and sys.modules["torch"].cuda.is_initialized():
            result["torch_memory"] = snapshot()
        return result


def storage_preflight(job, config, free):
    payload = job["sessions"] * (job["context"] + job["new_tokens"]) * 4 * \
        config["num_hidden_layers"] * config["num_key_value_heads"] * config["head_dim"]
    pool = min([job["pool_mib"], *job["resize_mib"]]) if job["mode"] == "tiered_dynamic" else job["pool_mib"]
    needed = max(0, payload - (pool + job["cpu_mib"]) * 2**20)
    disk_limit = job["disk_mib"] * 2**20
    if needed > disk_limit:
        return {"status": "insufficient_capacity", "estimated_cold_payload_bytes": needed,
                "configured_ssd_bytes": disk_limit, "device_budget_pass": None}
    # A page read into RAM may retain SSD backing. Reserve for all possible
    # backing slots, not only the instantaneous cold subset.
    physical = min(payload, disk_limit) if needed else 0
    if physical + 256 * 2**20 > free:
        return {"status": "insufficient_disk", "estimated_ssd_allocation_bytes": physical,
                "free_disk_bytes": free, "device_budget_pass": None}
    return None


def parse_worker_result(lines, exit_code):
    try:
        result = json.loads(next(line[15:] for line in reversed(lines)
                                 if line.startswith("BUDGET_RESULT: ")))
        if not isinstance(result, dict) or result.get("status") not in ("complete", "error"):
            raise ValueError("Invalid worker result object or status")
    except (StopIteration, ValueError) as error:
        result = {"status": "worker_error", "error": str(error),
                  "stdout_tail": chr(10).join(lines[-20:])}
    result["exit_code"] = exit_code
    if exit_code != 0:
        result["worker_reported_status"] = result["status"]
        result["status"] = "worker_error"
        result["error"] = f"Worker exited with code {exit_code}: " + result.get("error", "")
    return result


def run(job, args):
    if job["mode"].startswith("tiered"):
        config = json.loads((args.model_dir / "config.json").read_text())
        rejection = storage_preflight(job, config, shutil.disk_usage(args.scratch).free)
        if rejection is not None:
            return rejection
    python = args.vllm_python if job["mode"].startswith("vllm") else sys.executable
    sampler = None
    with tempfile.TemporaryFile(mode="w+") as samples, tempfile.TemporaryFile(mode="w+") as out, \
            tempfile.TemporaryFile(mode="w+") as err, tempfile.TemporaryDirectory(dir=args.scratch) as scratch:
        job = {**job, "scratch": scratch}
        baseline, ready = settled_device_memory(args.nvidia_smi, args.idle_baseline_mib)
        if not ready:
            return {"status": "device_busy", "device_baseline_mib": baseline,
                    "device_budget_pass": None, "error": "GPU did not return to the run's idle baseline"}
        sampler = subprocess.Popen([args.nvidia_smi, "--id=0", "--query-gpu=memory.used",
            "--format=csv,noheader,nounits", "-lms", "50"], stdout=samples, stderr=subprocess.DEVNULL)
        process = subprocess.Popen([str(python), str(Path(__file__).resolve()), "--worker", json.dumps(job)],
                                   stdout=out, stderr=err, start_new_session=True)
        try:
            process.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            result = {"status": "timeout", "timeout_seconds": args.timeout, "exit_code": process.returncode}
        else:
            out.seek(0)
            lines = out.read().splitlines()
            result = parse_worker_result(lines, process.returncode)
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass  # The worker and every child have already exited.
            sampler.terminate()
            sampler.wait(timeout=10)
        samples.seek(0)
        values = [int(line.strip()) for line in samples if line.strip().isdigit()]
        err.seek(0)
        result["stderr_tail"] = err.read()[-10000:]
        result["device_samples_mib"] = values
        result["device_sampling_interval_ms"] = 50
        result["device_peak_mib"] = max(values) if values else None
        after, stable = settled_device_memory(args.nvidia_smi, baseline)
        result["device_baseline_mib"] = baseline
        result["device_after_exit_mib"] = after
        result["device_baseline_stable"] = stable and abs(after - baseline) <= 16
        result["engine_peak_delta_mib"] = max(0, max(values) - baseline) if values else None
        result["device_budget_pass"] = bool(values) and result["device_baseline_stable"] and \
            result["engine_peak_delta_mib"] <= job["budget_mib"]
        result["budget_scope"] = "Whole-device sampled peak minus per-worker idle baseline, including engine " \
            "driver allocations; idle baseline must return within 16MiB. 50ms samples can miss spikes; " \
            "unrelated GPU activity can contaminate the delta. Torch allocator cap is not hardware isolation."
        return result


def device_memory(binary):
    process = subprocess.run([binary, "--id=0", "--query-gpu=memory.used",
        "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True, timeout=10)
    return int(process.stdout.strip())


def settled_device_memory(binary, target=None, timeout=60):
    """Wait for a quiet sampling window and delayed WSL process cleanup."""
    from collections import deque
    values = deque(maxlen=8)
    deadline = time.monotonic() + timeout
    while True:
        current = device_memory(binary)
        values.append(current)
        quiet = len(values) == values.maxlen and max(values) - min(values) <= 16
        if quiet and (target is None or max(values) <= target + 16):
            return min(values), True
        if time.monotonic() >= deadline:
            return current, False
        time.sleep(0.25)


def public_data(value):
    if isinstance(value, str):
        value = value.replace(str(ROOT), "<repo>").replace(str(ROOT.parent), "<bench>")
        value = re.sub(r"/(?:home|Users|runtime)/[^\s'\"]+/site-packages/", "<site-packages>/", value)
        return re.sub(r"/(?:home|Users)/[^/\s]+/", "/runtime/", value)
    if isinstance(value, dict):
        return {key: public_data(item) for key, item in value.items()}
    if isinstance(value, list):
        return [public_data(item) for item in value]
    return value


def validate_outputs(report):
    references = {}
    histories = {}
    for row in report["runs"]:
        if row["status"] == "complete" and row["mode"] in ("hf_gpu", "hf_reference", "vllm"):
            key = (row["context"], row["sessions"], "vllm" if row["mode"] == "vllm" else "hf")
            references.setdefault(key, row["generated_token_ids"])
            if row["mode"] == "vllm" and row.get("history_replay"):
                histories.setdefault(key, row["history_replay"])
    for row in report["runs"]:
        if row["status"] != "complete":
            continue
        key = (row["context"], row["sessions"], "vllm" if row["mode"].startswith("vllm") else "hf")
        reference = references.get(key)
        row["same_engine_gpu_output_equal"] = None if reference is None else row["generated_token_ids"] == reference
        if row["same_engine_gpu_output_equal"] is False:
            row["status"] = "output_mismatch"
        replay = row.get("history_replay")
        if replay and replay["output_equal_to_cold"] is False:
            row["status"] = "output_mismatch"
        if replay and key in histories:
            reference = histories[key]
            replay["variants_equal_to_gpu"] = all(
                variant["generated_token_ids"] == reference["variants"][name]["generated_token_ids"]
                for name, variant in replay["variants"].items())
            if not replay["variants_equal_to_gpu"]:
                row["status"] = "output_mismatch"


def benchmark(args):
    args.idle_baseline_mib, quiet = settled_device_memory(args.nvidia_smi, args.idle_baseline_mib)
    if not quiet:
        raise RuntimeError("GPU baseline is not stable; do not start a comparable matrix")
    sources = sorted((ROOT / "backends/linux").rglob("*.py")) + [Path(__file__).resolve(),
        ROOT / "scripts/benchmark_linux_inference.py", ROOT / "scripts/benchmark_vllm_budget.py"]
    sources += sorted((ROOT / "backends/linux").rglob("*.c"))
    report = {"schema": 1, "status": "running", "worker_exit_status_recorded": True,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sources
                          if p.is_file() and not p.name.startswith("._")},
        "native_library_sha256": digest(args.native_library),
        "model_files_sha256": {p.name: digest(p) for p in sorted(args.model_dir.glob("*"))
                                if p.is_file() and p.suffix in (".json", ".safetensors")},
        "settings": {k: os.path.relpath(v, ROOT) if isinstance(v, Path) else v for k, v in vars(args).items()
                     if k not in ("worker", "model_dir", "scratch", "output")},
        "scope": "Independent workers; fixed length greedy output; initialization excluded from inference wall. "
            "HF sessions are round-robin, vLLM uses its native scheduler: engine comparison, not plugin speedup. "
            "Device samples cover startup and inference; torch peaks cover measured HF scenario after warmup. "
            "WSL guest SSD, no cold NAND claim. Active-request dynamic resize only applies to HF TieredCache.",
        "runs": []}
    base = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()
            if k not in ("worker", "output", "contexts", "sessions", "trials", "modes")}
    args.scratch.mkdir(parents=True, exist_ok=True)
    for context in args.contexts:
        for sessions in args.sessions:
            for trial in range(args.trials):
                modes = args.modes[trial % len(args.modes):] + args.modes[:trial % len(args.modes)]
                for mode in modes:
                    job = {**base, "mode": mode, "context": context, "sessions": sessions}
                    row = {"context": context, "sessions": sessions, "trial": trial, "mode": mode,
                           **public_data(run(job, args))}
                    report["runs"].append(row)
                    save(args.output, report)
                    print(json.dumps({k: row.get(k) for k in ("context", "sessions", "trial", "mode",
                        "status", "decode_tokens_per_s", "device_peak_mib", "device_budget_pass")}), flush=True)
    report["status"] = "complete"
    validate_outputs(report)
    report["executed_sources_unchanged"] = all(
        digest(ROOT / name) == expected for name, expected in report["source_sha256"].items())
    report["native_library_unchanged"] = digest(args.native_library) == report["native_library_sha256"]
    if not report["executed_sources_unchanged"] or not report["native_library_unchanged"]:
        report["status"] = "invalid"
    save(args.output, report)
    if report["status"] == "invalid":
        raise RuntimeError("Executed sources or native library changed during benchmark")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scratch", type=Path, default=ROOT / "work/budget-scratch")
    parser.add_argument("--contexts", nargs="+", type=int, default=[2048, 8192, 16384, 32768])
    parser.add_argument("--sessions", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--modes", nargs="+", choices=["hf_gpu", "hf_reference", "tiered", "tiered_dynamic",
                        "vllm", "vllm_offload", "vllm_ssd", "vllm_fs"], default=["hf_gpu", "tiered", "vllm"])
    parser.add_argument("--history-churn", type=int, default=0)
    parser.add_argument("--hf-force-gqa", action="store_true",
                        help="Use Transformers' explicit native SDPA GQA option; applies to all HF modes")
    parser.add_argument("--vllm-attention-backend", default="auto",
                        choices=["auto", "FLASHINFER", "TRITON_ATTN", "FLASH_ATTN"])
    parser.add_argument("--vllm-kv-mib", type=int,
                        help="Explicit native attention KV pool, separate from the total engine target")
    parser.add_argument("--vllm-workspace-mib", type=int,
                        help="Explicit FlashInfer workspace option, applied equally to all vLLM modes")
    parser.add_argument("--idle-baseline-mib", type=int,
                        help="Previously measured idle device usage; wait for cleanup before each worker")
    parser.add_argument("--ssd-direct", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ssd-checksum-backend", choices=["auto", "native", "python"], default="auto")
    parser.add_argument("--vllm-wsl-pin-memory", action=argparse.BooleanOptionalAction, default=None,
                        help="Explicit opt-in/out for the pinned vLLM WSL2 memory setting")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--new-tokens", type=int, default=8)
    parser.add_argument("--budget-mib", type=int, default=2048)
    parser.add_argument("--headroom-mib", type=int, default=384)
    parser.add_argument("--pool-mib", type=int, default=256)
    parser.add_argument("--resize-mib", type=int, nargs="+", default=[64, 0, 128, 256])
    parser.add_argument("--cpu-mib", type=int, default=2048)
    parser.add_argument("--disk-mib", type=int, default=2048)
    parser.add_argument("--prefill-chunk", type=int, default=256)
    parser.add_argument("--park-between-sessions", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--native-library", type=Path, default=ROOT / "work/native/libliteinfer_store.so")
    parser.add_argument("--nvidia-smi", default="/usr/lib/wsl/lib/nvidia-smi")
    parser.add_argument("--vllm-python", type=Path, default=ROOT.parent / "vllm-budget-env/bin/python")
    args = parser.parse_args()
    if not args.worker:
        if not args.model_dir or not args.revision or not args.output:
            parser.error("Require model-dir, revision and output")
        if min(args.contexts + args.sessions + [args.trials, args.prefill_chunk, args.timeout,
                args.cpu_mib, args.disk_mib]) <= 0 or args.new_tokens < 2:
            parser.error("Counts must be positive; require >=2 output tokens")
        if args.budget_mib <= args.headroom_mib or min([args.pool_mib, args.headroom_mib] + args.resize_mib) < 0:
            parser.error("Invalid GPU budgets")
        if args.history_churn < 0:
            parser.error("History churn must be nonnegative")
        if any(value is not None and value <= 0 for value in
               (args.vllm_kv_mib, args.vllm_workspace_mib)) or \
                (args.idle_baseline_mib is not None and args.idle_baseline_mib < 0):
            parser.error("Require positive native KV/workspace sizes and nonnegative idle usage")
    return args


if __name__ == "__main__":
    args = arguments()
    if args.worker:
        print("BUDGET_RESULT: " + json.dumps(worker(json.loads(args.worker))))
    else:
        benchmark(args)
