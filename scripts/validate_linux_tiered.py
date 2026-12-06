#!/usr/bin/env python3
"""Evidence-producing regression and bounded page-lifecycle stress on Linux."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backends/linux"))


def stress(cycles: int) -> dict:
    import torch
    from liteinfer_linux.cache_config import BlockIdentity, TieredCacheConfig
    from liteinfer_linux.managed_store import ManagedPageStore
    with tempfile.TemporaryDirectory(dir=ROOT / "work") as directory:
        limits = TieredCacheConfig(Path(directory), gpu_bytes=0, cpu_bytes=16384,
                                   io_bytes=8192, disk_bytes=16384, max_pages=1)
        store = ManagedPageStore(limits, 4096, torch.device("cpu"))
        source = torch.zeros(4096, dtype=torch.uint8)
        identity = BlockIdentity("scope", "sequence", 0, 0, 64, "uint8", (4096,))
        started, cpu = time.perf_counter(), time.process_time()
        try:
            previous = None
            for index in range(cycles):
                source.fill_(index % 251)
                ref = store.put(identity, source)
                store.retain(ref)
                if store.lookup(identity) != ref or ref == previous:
                    raise RuntimeError("Logical slot identity/ABA failure")
                if index % 256 == 0 and not torch.equal(store.host_page(ref), source):
                    raise RuntimeError("Reused page payload differs")
                store.release(ref)
                store.release(ref)
                previous = ref
            if store.stats()["active_pages"] or len(store._generations) != 1:
                raise RuntimeError("Logical page/index leak")
            return {"cycles": cycles, "lifecycle_operations": cycles * 5,
                    "operations": "put, retain, lookup, release, release per cycle",
                    "wall_seconds": time.perf_counter() - started,
                    "cpu_seconds": time.process_time() - cpu, "stats": store.stats(),
                    "scope": "CPU lifecycle/identity stress; not a GPU, I/O or service soak test"}
        finally:
            store.close()


def main():
    import torch
    import transformers
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cycles", type=int, default=200000)
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--allow-skips", action="store_true")
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("Require positive stress cycles")
    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("Required CUDA host is unavailable")
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.discover(str(ROOT / "backends/linux/tests")))
    sources = sorted((ROOT / "backends/linux").rglob("*.py")) + sorted((ROOT / "backends/linux").rglob("*.c"))
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "environment": {"kernel": platform.release(), "torch": torch.__version__,
                              "transformers": transformers.__version__, "cuda": torch.version.cuda,
                              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
              "tests_run": result.testsRun, "skipped": result.skipped, "failures": result.failures,
              "errors": result.errors, "source_sha256":
              {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    for name in ("skipped", "failures", "errors"):
        report[name] = [(str(test), message) for test, message in report[name]]
    passed = result.wasSuccessful() and (args.allow_skips or not result.skipped)
    if passed:
        report["lifecycle_stress"] = stress(args.cycles)
    report["status"] = "complete" if passed else "failed"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not passed:
        raise RuntimeError("Regression failed or skipped required tests")


if __name__ == "__main__":
    main()
