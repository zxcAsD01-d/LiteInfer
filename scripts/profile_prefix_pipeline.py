#!/usr/bin/env python3
"""Paired Python/native IEEE-CRC pipeline ablation, including polling pressure.

Storage only: worker-summed stage times are not request latency. Busy polling
is a deliberate GIL stressor, not a claim about vLLM's scheduling frequency.
"""
import argparse
from datetime import datetime, timezone
import json
import mmap
from pathlib import Path
import sys
import tempfile
import time
import zlib

from benchmark_linux_inference import ROOT, digest, save

sys.path.insert(0, str(ROOT / "backends/linux"))
from liteinfer_linux.prefix_ssd import PrefixSSD


def transfer(cache, keys, views, batch, write, pause):
    submitted, completed = 0, 0
    started, cpu = time.perf_counter_ns(), time.process_time_ns()
    deadline = time.monotonic() + 120
    method = cache.submit_store if write else cache.submit_load
    while completed < len(keys):
        while submitted < len(keys) and cache.stats()["pending_jobs"] < cache.depth:
            end = min(len(keys), submitted + batch)
            method(submitted, keys[submitted:end], views[submitted:end])
            submitted = end
        results = cache.poll()
        for result in results:
            if not result.success:
                raise OSError(result.error)
            completed += min(batch, len(keys) - result.job_id)
        if time.monotonic() > deadline:
            raise TimeoutError("Prefix pipeline did not drain within 120 seconds")
        if pause and not results:
            time.sleep(0.0001)
    return {"wall_ns": time.perf_counter_ns() - started,
            "cpu_ns": time.process_time_ns() - cpu}


def measure(args, backend, batch, polling):
    size, count = args.block_kib * 1024, args.blocks
    with tempfile.TemporaryDirectory(dir=args.scratch) as directory:
        cache = PrefixSSD(Path(directory), size * count, size, args.depth, args.direct,
                          "native", args.native_library, True, args.workers, backend)
        mapping = mmap.mmap(-1, size * count)
        views = [memoryview(mapping)[i * size:(i + 1) * size] for i in range(count)]
        try:
            for i, view in enumerate(views):
                view[:] = bytes([i % 251]) * size
            expected = [zlib.crc32(view) for view in views]
            keys = [i.to_bytes(32, "little") for i in range(count)]
            stored = transfer(cache, keys, views, batch, True, polling == "yield")
            for view in views:
                view[:] = bytes(size)
            loaded = transfer(cache, keys, views, batch, False, polling == "yield")
            correct = [zlib.crc32(view) for view in views] == expected
            if not correct:
                raise RuntimeError("Native/legacy pipeline returned different KV bytes")
            return {"status": "complete", "payload_bytes": size * count,
                    "write": stored, "read": loaded, "stats": cache.stats(),
                    "all_bytes_crc_equal": correct}
        finally:
            cache.close()
            for view in views:
                view.release()
            mapping.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=ROOT / "work/ssd-prefix-scratch")
    parser.add_argument("--native-library", type=Path, default=ROOT / "work/native/libliteinfer_store.so")
    parser.add_argument("--block-kib", type=int, default=7168)
    parser.add_argument("--blocks", type=int, default=32)
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 32])
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--polling", nargs="+", choices=["busy", "yield"], default=["yield", "busy"])
    parser.add_argument("--direct", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if min([args.block_kib, args.blocks, args.depth, args.workers, args.trials, *args.batch]) <= 0:
        parser.error("Counts and sizes must be positive")
    if args.workers > args.depth:
        parser.error("Worker count must not exceed queue depth")
    args.scratch.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), ROOT / "backends/linux/liteinfer_linux/async_io.py",
               ROOT / "backends/linux/liteinfer_linux/prefix_ssd.py",
               ROOT / "backends/linux/liteinfer_linux/native/transfer.c"]
    report = {"schema": 1, "status": "running", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "settings": {key: str(value) if isinstance(value, Path) else value
                           for key, value in vars(args).items()},
              "source_sha256": {str(path.relative_to(ROOT)): digest(path) for path in sources},
              "native_library_sha256": digest(args.native_library),
              "scope": __doc__, "runs": []}
    for batch in args.batch:
        for polling in args.polling:
            for trial in range(args.trials):
                order = ("python", "native") if trial % 2 == 0 else ("native", "python")
                for backend in order:
                    try:
                        result = measure(args, backend, batch, polling)
                    except Exception as error:
                        result = {"status": "error", "error": f"{type(error).__name__}: {error}"}
                    row = {"batch": batch, "polling": polling, "trial": trial,
                           "checksum_backend": backend, **result}
                    report["runs"].append(row)
                    save(args.output, report)
                    print(json.dumps({k: row[k] for k in
                          ("batch", "polling", "trial", "checksum_backend", "status")}), flush=True)
    report["executed_sources_unchanged"] = all(digest(ROOT / p) == h
                                               for p, h in report["source_sha256"].items())
    report["native_library_unchanged"] = digest(args.native_library) == report["native_library_sha256"]
    report["status"] = "complete" if (report["executed_sources_unchanged"] and
                                      report["native_library_unchanged"]) else "invalid"
    save(args.output, report)
    if report["status"] != "complete" or any(row["status"] != "complete" for row in report["runs"]):
        raise RuntimeError("Pipeline ablation failed; inspect all recorded rows")


if __name__ == "__main__":
    main()
