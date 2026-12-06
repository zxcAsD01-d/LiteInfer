#!/usr/bin/env python3
"""Isolated-process A/B of the online tiered adapter, including agent rollback."""
import argparse
import copy
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

from benchmark_linux_inference import (ROOT, decode, digest, forward, input_tokens,
                                       load_model, memory_snapshot, prefill, save, warmup)

MODES = ("dynamic_gpu", "dynamic_cpu_offload", "paged", "tiered_hot",
         "tiered_constrained", "tiered_direct")


def make_cache(model, job):
    from transformers.cache_utils import DynamicCache
    from liteinfer_linux.branch_cache import BranchingCache
    from liteinfer_linux.cache_config import CacheScope, TieredCacheConfig
    from liteinfer_linux.tiered_cache import TieredCache
    if job["mode"].startswith("dynamic"):
        return DynamicCache(config=model.config, offloading=job["mode"] == "dynamic_cpu_offload")
    if job["mode"] == "paged":
        return BranchingCache(model.config, Path(job["scratch"]), disk_bytes=job["disk_mib"] * 2**20,
                              cpu_bytes=job["cpu_mib"] * 2**20, max_tokens=job["context"] + 128,
                              dtype=model.dtype, max_branches=job["branches"] + 1)
    shape, page_bytes = TieredCache._geometry(model.config,
        TieredCacheConfig(Path(job["scratch"])), model.dtype, 1)
    pages = (job["context"] + 128 + shape[-2] - 1) // shape[-2] * model.config.num_hidden_layers
    gpu_bytes = ((pages * 10 + 8) // 9 + 1) * page_bytes if job["mode"] == "tiered_hot" else job["gpu_mib"] * 2**20
    limits = TieredCacheConfig(Path(job["scratch"]), gpu_bytes=gpu_bytes,
        cpu_bytes=job["cpu_mib"] * 2**20, io_bytes=job["io_mib"] * 2**20,
        disk_bytes=job["disk_mib"] * 2**20, workspace_bytes=job["workspace_mib"] * 2**20,
        max_tokens=job["context"] + 128, prefetch_depth=job["prefetch_depth"],
        checkpoint_bytes=job["checkpoint_mib"] * 2**20,
        heat_half_life=job["heat_half_life"],
        max_branches=job["branches"] + 1, direct=job["mode"] == "tiered_direct",
        io_backend=job["io_backend"], native_library=Path(job["native_library"]), trace=job.get("trace", False))
    return TieredCache(model.config, limits, CacheScope(job["revision"]), dtype=model.dtype)


def close(cache):
    if hasattr(cache, "close"):
        cache.close()


def logit_digest(value):
    import torch
    return hashlib.sha256(value.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def validate(model, tokenizer, job):
    import torch
    from transformers.cache_utils import DynamicCache
    native, actual, hashes = DynamicCache(config=model.config), make_cache(model, job), []
    try:
        for step, count in enumerate((63, 3, 65, 1, 1)):
            tokens = input_tokens(tokenizer, count, step + 1000)
            expected = forward(model, tokens, native)
            output = forward(model, tokens, actual)
            if not torch.equal(output, expected):
                raise RuntimeError(f"Full logits mismatch at validation step {step}")
            hashes.append(logit_digest(output))
        return {"all_logits_bitwise_equal": True, "logits_sha256": hashes}
    finally:
        close(actual)


def metrics(caches):
    unique = {id(c.store): c.store.stats() for c in caches if hasattr(c, "store")}
    return {"stores": list(unique.values()),
            "sessions": [c.stats() for c in caches if hasattr(c, "stats")]}


def settle(caches):
    stores = {id(c.store): c.store for c in caches if hasattr(c, "store")}
    for store in stores.values():
        if hasattr(store, "drain"):
            store.drain()


def decode_scenario(model, tokenizer, job):
    import torch
    inputs = [input_tokens(tokenizer, job["context"], i) for i in range(job["sessions"])]
    caches = []
    started, cpu = time.perf_counter(), time.process_time()
    try:
        for _ in inputs:
            caches.append(make_cache(model, job))
        current, first = prefill(model, inputs, caches, job["prefill_chunk"], started)
        ids, latency, intervals, seconds = decode(model, current, caches, job["new_tokens"],
                                                 [started + ms / 1000 for ms in first])
        settle(caches)
        torch.cuda.synchronize()
        wall, cpu_seconds = time.perf_counter() - started, time.process_time() - cpu
        return {"wall_seconds": wall, "cpu_seconds": cpu_seconds, "decode_tokens_per_s":
                (job["new_tokens"] - 1) * len(caches) / seconds,
                "ttft_ms_by_session": first, "decode_step_ms": latency,
                "inter_token_ms_by_session": intervals, "generated_token_ids": ids,
                "cache": metrics(caches)}
    finally:
        for cache in caches:
            close(cache)


class AgentSession:
    def __init__(self, cache):
        self.cache, self.saved = cache, {}
        self.rollback_ms = []

    def checkpoint(self, name):
        if hasattr(self.cache, "checkpoint"):
            self.cache.checkpoint(name)
        else:
            self.saved[name] = copy.deepcopy(self.cache)

    def rollback(self, name):
        import torch
        torch.cuda.synchronize()
        start = time.perf_counter()
        if hasattr(self.cache, "rollback"):
            self.cache.rollback(name)
        else:
            self.cache = copy.deepcopy(self.saved[name])
        torch.cuda.synchronize()
        self.rollback_ms.append((time.perf_counter() - start) * 1000)

    def close(self):
        self.saved.clear()
        close(self.cache)


def branch_sequence(model, session, tokens):
    a, b, probe = tokens
    session.checkpoint("root")
    outputs = [forward(model, a, session.cache)]
    session.checkpoint("a")
    session.rollback("root")
    outputs.append(forward(model, b, session.cache))
    session.checkpoint("b")
    session.rollback("a")
    outputs.append(forward(model, probe, session.cache))
    session.rollback("b")
    outputs.append(forward(model, probe, session.cache))
    return outputs


def branches_scenario(model, tokenizer, job):
    import torch
    prefix = input_tokens(tokenizer, job["context"], 0)
    branches = [[input_tokens(tokenizer, count, i + offset) for count, offset in
                 ((8, 100), (8, 200), (1, 300))] for i in range(job["branches"])]
    sessions, outputs, fork_ms = [], [], []
    started, cpu = time.perf_counter(), time.process_time()
    try:
        root = AgentSession(make_cache(model, job))
        sessions.append(root)
        for tokens in prefix.split(job["prefill_chunk"], dim=-1):
            forward(model, tokens, root.cache)
        for tokens in branches:
            torch.cuda.synchronize()
            begin = time.perf_counter()
            cache = root.cache.fork() if hasattr(root.cache, "fork") else copy.deepcopy(root.cache)
            session = AgentSession(cache)
            sessions.append(session)
            torch.cuda.synchronize()
            fork_ms.append((time.perf_counter() - begin) * 1000)
            outputs.extend(branch_sequence(model, session, tokens))
        settle([session.cache for session in sessions])
        torch.cuda.synchronize()
        wall, cpu_seconds = time.perf_counter() - started, time.process_time() - cpu
        return {"wall_seconds": wall, "cpu_seconds": cpu_seconds, "fork_ms": fork_ms,
                "rollback_ms": [ms for s in sessions for ms in s.rollback_ms],
                "logits_sha256": [logit_digest(output) for output in outputs],
                "cache": metrics([session.cache for session in sessions])}
    finally:
        for session in sessions:
            session.close()


def worker(job):
    import torch
    import transformers
    model, tokenizer = load_model(job)
    with torch.inference_mode():
        validation = validate(model, tokenizer, job)
        warmup(model)
        before = memory_snapshot()
        torch.cuda.reset_peak_memory_stats()
        initial = torch.cuda.memory_allocated()
        profiling = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA]) if job.get("profile_path") else nullcontext()
        with profiling as profile:
            result = (decode_scenario if job["scenario"] == "decode" else branches_scenario)(model, tokenizer, job)
        if profile is not None:
            profile.export_chrome_trace(job["profile_path"])
            result["cuda_trace_event_count"] = sum(str(e.device_type).endswith("CUDA") for e in profile.events())
            result["trace_summary"] = [{"name": e.key, "calls": e.count,
                "cpu_total_us": e.cpu_time_total, "device_total_us": e.device_time_total}
                for e in profile.key_averages() if e.key.startswith("liteinfer.")]
    return {"status": "complete", **result, "validation": validation,
            "memory_before": before, "memory_after": memory_snapshot(),
            "gpu_initial_allocated_bytes": initial, "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "environment": {"torch": torch.__version__, "transformers": transformers.__version__,
                            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}}


def run(job):
    process = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", json.dumps(job)],
                             capture_output=True, text=True, timeout=1800)
    if process.returncode:
        return {"status": "error", "exit_code": process.returncode, "stderr": process.stderr[-10000:]}
    return json.loads(process.stdout)


def benchmark(args):
    sources = (list((ROOT / "backends/linux").rglob("*.py")) +
               list((ROOT / "backends/linux").rglob("*.c")) + [Path(__file__).resolve(),
               ROOT / "scripts/benchmark_linux_inference.py", ROOT / "scripts/build_linux_native.py"])
    report = {"schema": 1, "status": "running", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "kernel": platform.release(), "python": platform.python_version(),
              "native_library_sha256": digest(args.native_library) if args.native_library.is_file() else None,
              "model_id": args.model_id, "revision": args.revision,
              "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sorted(sources)},
              "model_files_sha256": {p.name: digest(p) for p in sorted(args.model_dir.glob("*"))
                                     if p.is_file() and p.suffix in (".json", ".safetensors")},
              "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                           if k not in ("worker", "model_dir", "output", "scratch")},
              "scope": "WSL2 guest storage; no cold NAND claim. Independent process per row. Model loading, "
                       "tokenization, separate bitwise validation and warmup excluded. Cache construction and "
                       "all scenario work and pending I/O drain included; cleanup and output hashing excluded. "
                       "Branch scenario is complete wall time, not decode throughput. "
                       "RSS/PSS include model. CPU/I/O pools, GPU pages, workspaces and checkpoints reported "
                       "separately; bounded Python index size is not a hard RSS budget. Background POSIX "
                       "native vector I/O is not io_uring. No vLLM/Qwen4 claim.", "runs": []}
    base = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()
            if k not in ("worker", "output", "contexts", "scenarios", "trials", "modes")}
    references = {}
    for scenario in args.scenarios:
        for context in args.contexts:
            for trial in range(args.trials):
                modes = args.modes[trial % len(args.modes):] + args.modes[:trial % len(args.modes)]
                for mode in modes:
                    job = {**base, "scenario": scenario, "context": context, "mode": mode}
                    row = {"scenario": scenario, "context": context, "trial": trial, "mode": mode, **run(job)}
                    if row["status"] == "complete":
                        signature = row.get("generated_token_ids", row.get("logits_sha256"))
                        key = (scenario, context)
                        expected = references.setdefault(key, signature)
                        if signature != expected:
                            row.update(status="invalid", error="Outputs differ across modes or trials")
                    report["runs"].append(row)
                    save(args.output, report)
                    print(f"{scenario=} {context=} {trial=} {mode=}: {row['status']} {row.get('wall_seconds')}", flush=True)
    report["status"] = "complete" if all(r["status"] == "complete" for r in report["runs"]) else "failed"
    save(args.output, report)
    if report["status"] != "complete":
        raise RuntimeError("Benchmark has failed or non-equivalent rows; inspect the saved report")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scratch", type=Path, default=Path("work/tiered-kv"))
    parser.add_argument("--native-library", type=Path, default=Path("work/native/libliteinfer_store.so"))
    parser.add_argument("--io-backend", choices=("auto", "posix", "native"), default="native")
    parser.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    parser.add_argument("--scenarios", choices=("decode", "branches"), nargs="+", default=["decode", "branches"])
    parser.add_argument("--contexts", type=int, nargs="+", default=[2048])
    for name, default in (("trials", 5), ("sessions", 1), ("branches", 4), ("new-tokens", 16),
                          ("prefill-chunk", 256), ("gpu-mib", 32), ("cpu-mib", 32),
                          ("disk-mib", 512), ("io-mib", 4), ("workspace-mib", 128), ("prefetch-depth", 4)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--checkpoint-mib", type=int, default=128)
    parser.add_argument("--heat-half-life", type=int, default=8192)
    args = parser.parse_args()
    if not args.worker:
        if not args.model_dir or not args.revision or not args.output:
            parser.error("Require model-dir, pinned revision and output")
        positive = args.contexts + [args.trials, args.sessions, args.branches, args.prefill_chunk,
                                    args.cpu_mib, args.disk_mib, args.io_mib, args.workspace_mib,
                                    args.checkpoint_mib, args.prefetch_depth, args.heat_half_life]
        if min(positive) <= 0 or args.new_tokens < 2 or args.gpu_mib < 0:
            parser.error("Invalid count or byte budget")
    return args


if __name__ == "__main__":
    args = arguments()
    if args.worker:
        print(json.dumps(worker(json.loads(args.worker))))
    else:
        benchmark(args)
