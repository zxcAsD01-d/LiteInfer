#!/usr/bin/env python3
"""Record tests against the installed, pinned vLLM external SSD tier API."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backends/linux"))


def sources():
    paths = sorted((ROOT / "backends/linux").rglob("*.py")) + [Path(__file__)]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths if not p.name.startswith("._")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if version("vllm") != "0.34.0":
        raise RuntimeError("Contract tests require vllm==0.34.0")
    frozen = sources()
    suite = unittest.defaultTestLoader.discover(str(ROOT / "backends/linux/tests_vllm"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    unchanged = sources() == frozen
    passed = result.wasSuccessful() and result.testsRun > 0 and not result.skipped and unchanged
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "status": "complete" if passed else "failed", "tests_run": result.testsRun,
              "source_sha256": frozen, "executed_sources_unchanged": unchanged,
              "environment": {name: version(name) for name in ("vllm", "torch", "transformers")}}
    for name in ("skipped", "failures", "errors"):
        report[name] = [(str(test), message) for test, message in getattr(result, name)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not passed:
        raise RuntimeError("vLLM contract tests failed, skipped or sources changed")


if __name__ == "__main__":
    main()
