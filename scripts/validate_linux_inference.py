#!/usr/bin/env python3
"""Force real-weight logits validation through direct reads with no CPU LRU."""
import argparse
import json
from pathlib import Path

from benchmark_linux_inference import ROOT, digest, manifest, run_worker, save


def validate(args) -> dict:
    report = manifest(args)
    source = Path(__file__).resolve()
    report["source_sha256"][str(source.relative_to(ROOT))] = digest(source)
    args.scratch.mkdir(parents=True, exist_ok=True)
    job = {**vars(args), "model_dir": str(args.model_dir.resolve()),
           "scratch": str(args.scratch.resolve()), "mode": "validate",
           "context": 256, "sessions": 1}
    job.pop("output")
    result = run_worker(job)
    swap = result["swap"]
    if (not result["all_logits_bitwise_equal"] or result["max_abs_difference"] != 0
            or swap["read_bytes"] <= 0 or swap["hits"] != 0):
        raise RuntimeError("Validation must be lossless and read the direct file without LRU hits")
    report.update(status="complete", validation=result)
    report.pop("runs")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=Path("work/live-kv"))
    parser.set_defaults(cpu_mib=0, disk_mib=512, page_tokens=64, new_tokens=16, prefill_chunk=256)
    arguments = parser.parse_args()
    result = validate(arguments)
    save(arguments.output, result)
    print(json.dumps(result["validation"], indent=2))
