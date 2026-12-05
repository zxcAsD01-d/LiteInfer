#!/usr/bin/env python3
"""Reproducible CUDA microbenchmarks; never present these as model throughput."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backends/linux"))

import torch

from liteinfer_linux.common import environment
from liteinfer_linux.geometry import load_geometry
from liteinfer_linux.memory import file_benchmark, transfer_benchmark
from liteinfer_linux.pager import pager_benchmark
from liteinfer_linux.policies import simulate
from liteinfer_linux.qsa import packing_benchmark
from liteinfer_linux.traces import access_trace


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=Path("work/linux-kv"))
    parser.add_argument("--contexts", type=int, nargs="+", default=[8192, 32768, 131072])
    parser.add_argument("--sizes-mib", type=int, nargs="+", default=[1, 16, 64, 256])
    parser.add_argument("--trials", type=int, default=25)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--capacity-groups", type=int, default=1024)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--skip-pager", action="store_true")
    result = parser.parse_args()
    if min(result.contexts + result.sizes_mib + [result.trials, result.threads, result.capacity_groups]) <= 0:
        parser.error("Sizes, trials, threads and capacities must be positive")
    if result.steps < 16:
        parser.error("At least 16 trace steps are required")
    return result


def save(path: Path, report: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def context_cases(args: argparse.Namespace, geometry, context: int) -> dict[str, object]:
    result = {"packing": packing_benchmark(geometry, context, args.trials, args.seed)}
    for locality in ("hot_shift", "uniform"):
        trace = access_trace(context // geometry.group_tokens, geometry.selected_groups,
                             args.steps, args.seed, locality)
        row = {"policy": simulate(trace, args.capacity_groups, geometry.bytes_per_group)}
        if not args.skip_pager:
            row["gpu_pager"] = pager_benchmark(geometry, context, trace, args.capacity_groups)
        result[locality] = row
    return result


def main() -> None:
    args = arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires a CUDA GPU")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    geometry, model = load_geometry(args.model_config)
    report = {"schema": 1, "status": "running", "environment": environment(ROOT),
              "model": model, "settings": {k: str(v) if isinstance(v, Path) else v
                                               for k, v in vars(args).items()},
              "scope": "Synthetic access traces and real CUDA tensor transfers; no model weights or token/s"}
    start = time.perf_counter()
    report["transfer"] = transfer_benchmark(args.sizes_mib, args.trials)
    report["file_load"] = file_benchmark(args.scratch, min(64, max(args.sizes_mib)), args.trials)
    report["contexts"] = {}
    save(args.output, report)
    for context in args.contexts:
        report["contexts"][str(context)] = context_cases(args, geometry, context)
        save(args.output, report)
        print(json.dumps({"completed_context": context, "elapsed_seconds": time.perf_counter() - start}), flush=True)
    report["status"] = "complete"
    report["elapsed_seconds"] = time.perf_counter() - start
    report["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
    save(args.output, report)


if __name__ == "__main__":
    main()
