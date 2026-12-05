"""Measurement helpers with explicit CUDA synchronization and raw samples."""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import time

import torch


def summarize(samples: list[float], byte_count: int = 0) -> dict[str, object]:
    if not samples or min(samples) <= 0:
        raise ValueError("Measurements must be nonempty and positive")
    ordered = sorted(samples)
    median = statistics.median(samples)
    return {"samples_ms": samples, "trials": len(samples), "p50_ms": median,
            "p95_ms": ordered[min(len(ordered) - 1, int(.95 * len(ordered)))],
            "payload_bytes": byte_count,
            "payload_GB_per_s": byte_count / (median * 1e6) if byte_count else None}


def timed(operation: Callable[[], object], cuda: bool = True) -> float:
    if cuda:
        torch.cuda.synchronize()
    start = time.perf_counter_ns()
    operation()
    if cuda:
        torch.cuda.synchronize()
    return (time.perf_counter_ns() - start) / 1e6


def interleaved(cases: dict[str, Callable[[], object]], trials: int,
                warmup: int = 4, cuda: bool = True) -> dict[str, list[float]]:
    samples: dict[str, list[float]] = {name: [] for name in cases}
    names = list(cases)
    for step in range(warmup + trials):
        order = names[step % len(names):] + names[:step % len(names)]
        for name in order:
            elapsed = timed(cases[name], cuda)
            if step >= warmup:
                samples[name].append(elapsed)
    return samples


def command(args: list[str]) -> dict[str, object]:
    result = subprocess.run(args, capture_output=True, text=True, timeout=30)
    return {"exit_code": result.returncode, "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip()}


def environment(root: Path) -> dict[str, object]:
    device = torch.cuda.get_device_properties(0)
    smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    files = list((root / "backends/linux/liteinfer_linux").glob("*.py"))
    files += list((root / "backends/linux/liteinfer_linux/native").glob("*.c"))
    files += list((root / "scripts").glob("*linux*.py"))
    sources = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in files}
    return {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "platform": platform.platform(), "gpu": device.name,
            "compute_capability": [device.major, device.minor],
            "gpu_memory_bytes": device.total_memory, "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda, "cpu_threads": torch.get_num_threads(),
            "cpu_count": os.cpu_count(), "memory": command(["free", "-b"]),
            "gpu_status": command([smi]),
            "source_commit": command(["git", "-C", str(root), "rev-parse", "HEAD"]),
            "source_sha256": sources}
