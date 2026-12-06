#!/usr/bin/env python3
"""A separate, explicitly instrumented run; never mix this with timing trials."""
import argparse
import json
from pathlib import Path

from benchmark_linux_tiered import worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    args.trace.parent.mkdir(parents=True, exist_ok=True)
    job = {**report["settings"], "revision": report["revision"],
           "model_dir": str(args.model_dir.resolve()), "mode": "tiered_constrained",
           "scratch": str((args.trace.parent / "profile-swap").resolve()),
           "scenario": "decode", "context": report["settings"]["contexts"][0],
           "new_tokens": 4, "trace": True, "profile_path": str(args.trace.resolve())}
    result = {"scope": "Instrumented diagnostic run; not a performance trial", **worker(job)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
