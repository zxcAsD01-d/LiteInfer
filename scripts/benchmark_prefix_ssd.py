#!/usr/bin/env python3
"""Compare LiteInfer slots and vLLM native FS I/O on identical host buffers.

Storage microbenchmark only, not DeepInfer/3FS or end-to-end inference.
Direct mode is explicit and has no buffered fallback.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import mmap
from pathlib import Path
import random
import sys
import tempfile
import time
import zlib

from benchmark_linux_inference import ROOT, digest, save

sys.path.insert(0, str(ROOT / "backends/linux"))
from liteinfer_linux.prefix_ssd import PrefixSSD


class SlotBackend:
    def __init__(self, root, size, count, args):
        self.cache = PrefixSSD(root, size * count, size, args.depth, args.direct,
                               "native", args.native_library, checksum=args.checksum, workers=args.depth,
                               checksum_backend=args.checksum_backend)

    def lookup(self, keys):
        return [self.cache.lookup(key) == "hit" for key in keys]

    def submit(self, job_id, keys, buffers, write):
        method = self.cache.submit_store if write else self.cache.submit_load
        method(job_id, keys, buffers)

    def drain(self):
        results = self.cache.poll(wait=True)
        if any(not result.success for result in results):
            raise OSError(str([result.error for result in results if not result.success]))

    def close(self):
        self.cache.close()


class FileBackend:
    def __init__(self, root, size, count, args):
        from vllm.v1.kv_offload.tiering.fs.io import batch_load_block, batch_store_block
        self.root, self.size, self.direct = root, size, args.direct
        self.load, self.store = batch_load_block, batch_store_block
        self.pool = ThreadPoolExecutor(max_workers=args.depth)
        self.pending = []

    def paths(self, keys):
        return [str(self.root / (key.hex() + ".bin")) for key in keys]

    def lookup(self, keys):
        return [Path(path).is_file() for path in self.paths(keys)]

    def submit(self, job_id, keys, buffers, write):
        # One native batch call over one leased contiguous primary buffer.
        primary = buffers[0].obj
        offsets = [index * self.size for index in range(len(keys))]
        task = self.store if write else self.load
        self.pending.append(self.pool.submit(task, self.paths(keys), memoryview(primary),
                                              offsets, self.size, self.direct))

    def drain(self):
        pending, self.pending = self.pending, []
        for future in pending:
            future.result()

    def close(self):
        self.pool.shutdown(wait=True)


def run_transfers(backend, keys, views, batch, depth, write):
    begin, cpu = time.perf_counter(), time.process_time()
    for group in range(0, len(keys), batch * depth):
        for index in range(group, min(group + batch * depth, len(keys)), batch):
            selected = keys[index:index + batch]
            backend.submit(index, selected, views[index:index + batch], write)
        backend.drain()
    return {"seconds": time.perf_counter() - begin, "cpu_seconds": time.process_time() - cpu}


def measure(mode, size, batch, args):
    count = args.blocks
    with tempfile.TemporaryDirectory(dir=args.scratch) as directory:
        backend = (SlotBackend if mode == "liteinfer" else FileBackend)(
            Path(directory), size, count, args)
        mappings, views = [], []
        try:
            # Separate page-aligned mappings per submitted batch are necessary
            # for identical FS and slot-buffer offsets and safe concurrent leases.
            for offset in range(0, count, batch):
                mapping = mmap.mmap(-1, min(batch, count - offset) * size)
                mappings.append(mapping)
                for index in range(min(batch, count - offset)):
                    view = memoryview(mapping)[index * size:(index + 1) * size]
                    view[:] = bytes([(offset + index) % 251]) * size
                    views.append(view)
            keys = [index.to_bytes(32, "little") for index in range(count)]
            expected = [zlib.crc32(view) for view in views]
            stored = run_transfers(backend, keys, views, batch, args.depth, True)
            lookup = measure_lookup(backend, keys)
            order = list(range(count // batch))
            random.Random(71).shuffle(order)
            shuffled = [index for group in order for index in range(group * batch, (group + 1) * batch)]
            for view in views:
                view[:] = bytes(size)
            loaded = run_transfers(backend, [keys[index] for index in shuffled],
                [views[index] for index in shuffled], batch, args.depth, False)
            correct = [zlib.crc32(view) for view in views] == expected
            stats = backend.cache.stats() if mode == "liteinfer" else None
            return {"status": "complete" if correct else "corruption",
                    "payload_bytes": size * count, "write": stored, "read": loaded,
                    "lookup_ns_per_key": lookup, "all_bytes_crc_equal": correct, "stats": stats}
        finally:
            backend.close()
            for view in views:
                view.release()
            for mapping in mappings:
                mapping.close()


def measure_lookup(backend, keys):
    begin = time.perf_counter_ns()
    for _ in range(50):
        if not all(backend.lookup(keys)):
            raise RuntimeError("A completed prefix disappeared before capacity pressure")
    return (time.perf_counter_ns() - begin) / (50 * len(keys))


def main():
    import vllm
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=ROOT / "work/ssd-prefix-scratch")
    parser.add_argument("--native-library", type=Path, default=ROOT / "work/native/libliteinfer_store.so")
    parser.add_argument("--block-kib", type=int, nargs="+", default=[256, 1024, 4096])
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 16])
    parser.add_argument("--blocks", type=int, default=64)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--direct", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--checksum", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--checksum-backend", choices=["auto", "native", "python"], default="auto")
    args = parser.parse_args()
    if min(args.block_kib + args.batch + [args.blocks, args.depth, args.trials]) <= 0:
        parser.error("Require positive counts and sizes")
    if any(args.blocks % batch for batch in args.batch):
        parser.error("Block count must be a multiple of each batch size")
    args.scratch.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), ROOT / "backends/linux/liteinfer_linux/async_io.py",
               ROOT / "backends/linux/liteinfer_linux/prefix_ssd.py"]
    report = {"schema": 1, "status": "running", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "settings": {key: value for key, value in vars(args).items() if not isinstance(value, Path)},
        "vllm_version": vllm.__version__, "native_library_sha256": digest(args.native_library),
        "source_sha256": {str(path.relative_to(ROOT)): digest(path) for path in sources},
        "scope": "WSL guest ext4; storage-only, same aligned buffers and direct flag, no fsync durability. "
            "Equal depth I/O workers and identical batched buffers. LiteInfer CRC32 setting recorded; FS has no stored CRC. "
            "Lookup compares resident hash vs synchronous filesystem metadata, not vLLM async lookup scheduler. "
            "Warm recent dataset; direct guest I/O does not establish cold host NAND. Not DeepInfer/3FS.", "runs": []}
    for size in args.block_kib:
        for batch in args.batch:
            for trial in range(args.trials):
                for mode in (["liteinfer", "vllm_fs"] if trial % 2 else ["vllm_fs", "liteinfer"]):
                    try:
                        result = measure(mode, size * 1024, batch, args)
                    except Exception as error:
                        result = {"status": "error", "error": f"{type(error).__name__}: {error}"}
                    row = {"block_kib": size, "batch": batch, "trial": trial, "mode": mode, **result}
                    report["runs"].append(row)
                    save(args.output, report)
                    print(json.dumps({key: row.get(key) for key in ("block_kib", "batch", "trial", "mode", "status")}), flush=True)
    report["executed_sources_unchanged"] = all(digest(ROOT / path) == expected
        for path, expected in report["source_sha256"].items())
    report["native_library_unchanged"] = digest(args.native_library) == report["native_library_sha256"]
    report["status"] = "complete" if report["executed_sources_unchanged"] and report["native_library_unchanged"] else "invalid"
    save(args.output, report)


if __name__ == "__main__":
    main()
