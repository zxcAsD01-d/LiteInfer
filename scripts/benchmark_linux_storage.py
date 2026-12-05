#!/usr/bin/env python3
"""Linux native storage + CUDA placement; synthetic attention, not model inference."""
import argparse
import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backends/linux"))

import numpy as np
import torch

from liteinfer_linux.common import command, environment
from liteinfer_linux.geometry import load_geometry
from liteinfer_linux.qsa import source_tensor
from liteinfer_linux.storage import library
from liteinfer_linux.storage_bench import (index_benchmark, io_benchmark, pipeline_benchmark,
                                          session_trace, tiered_benchmark)
from benchmark_linux_kv import save


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path, default=Path("work/native/libliteinfer_store.so"))
    parser.add_argument("--model-config", type=Path, default=Path("benchmarks/configs/qwen4-35b-a3b.json"))
    parser.add_argument("--scratch", type=Path, default=Path("work/linux-storage"))
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--sessions", type=int, default=4)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--capacity-groups", type=int, default=4096)
    parser.add_argument("--attention-repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    if min(args.context, args.sessions, args.steps, args.trials,
           args.capacity_groups, args.attention_repeats) <= 0 or args.steps < 4:
        parser.error("Require positive parameters and at least four steps")
    return args


def run(args, geometry, report, lib):
    groups = args.context // geometry.group_tokens
    source = source_tensor(groups * args.sessions, geometry)
    keys = np.concatenate([np.arange(groups, dtype=np.uint64) | np.uint64(session << 32)
                           for session in range(args.sessions)])
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="kv-blocks-") as temporary:
        path = Path(temporary) / "blocks.bin"
        with path.open("wb") as file:
            source.view(torch.uint8).numpy().tofile(file)
            file.flush()
            os.fsync(file.fileno())
        report["payload_file_bytes"] = path.stat().st_size
        report["filesystem"] = command(["findmnt", "-T", str(path), "-J"])
        trace = session_trace(groups, geometry.selected_groups, args.sessions, args.steps, args.seed)
        report["index"] = index_benchmark(lib, path, keys, geometry.bytes_per_group, trace, 100)
        save(args.output, report)
        if find_spec("triton") is not None:
            report["tiered"] = tiered_benchmark(lib, path, keys, source, geometry, groups,
                                                   trace, args.capacity_groups)
            save(args.output, report)
            print("Completed three-tier placement", flush=True)
        for locality in ("hot_shift", "contiguous"):
            jobs = trace if locality == "hot_shift" else session_trace(
                groups, geometry.selected_groups, args.sessions, args.steps, args.seed, True)
            report[locality] = io_benchmark(lib, path, keys, source, geometry, groups,
                                             jobs, args.capacity_groups)
            save(args.output, report)
            print(f"Completed storage {locality}", flush=True)
        report["pipeline"] = pipeline_benchmark(lib, path, keys, source, geometry, groups,
            trace, args.capacity_groups, args.trials, args.attention_repeats)


def main():
    args = arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.set_num_threads(4)
    args.scratch.mkdir(parents=True, exist_ok=True)
    geometry, model = load_geometry(args.model_config)
    if args.context % geometry.group_tokens or args.context // geometry.group_tokens < 3 * geometry.selected_groups:
        raise ValueError("Context must contain at least three selection budgets in complete groups")
    lib = library(args.library)
    probe = lib.li_uring_probe()
    report = {"schema": 1, "status": "running", "environment": environment(ROOT),
              "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "model": model, "io_uring_setup_probe": probe,
              "native_library_sha256": hashlib.sha256(args.library.read_bytes()).hexdigest(),
              "io_uring_compiled": bool(lib.li_uring_compiled()),
              "io_uring_note": "Optional readv queue depth 32; no SQPOLL or fixed-buffer claim"}
    start = time.perf_counter()
    run(args, geometry, report, lib)
    report.update(status="complete", elapsed_seconds=time.perf_counter() - start,
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
    save(args.output, report)
    print(json.dumps({"output": str(args.output), "elapsed_seconds": report["elapsed_seconds"]}))


if __name__ == "__main__":
    main()
