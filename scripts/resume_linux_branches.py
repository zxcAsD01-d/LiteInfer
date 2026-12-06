#!/usr/bin/env python3
"""Resume missing samples only after checking frozen sources, weights and workers."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from benchmark_linux_branches import MODES, read_micro
from benchmark_linux_inference import ROOT, digest, save


def verify_inputs(report, model_dir):
    active = subprocess.run(["pgrep", "-af", "[p]ython.*scripts/benchmark_linux_branches.py"],
                            capture_output=True, text=True)
    if active.returncode != 1:
        raise RuntimeError("Another branch worker may still be active; inspect it before resuming")
    for name, expected in report["source_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    for name, expected in report["model_files_sha256"].items():
        if digest(model_dir / name) != expected:
            raise ValueError(f"Frozen model file changed: {name}")


def completed_samples(report):
    completed, references = set(), {}
    settings = report["settings"]
    for row in report["runs"]:
        key = row["context"], row["trial"], row["mode"]
        if (key in completed or row["status"] != "complete" or key[0] not in settings["contexts"]
                or key[1] not in range(settings["trials"]) or key[2] not in MODES):
            raise ValueError("Invalid or duplicate saved sample")
        reference = references.setdefault(row["context"], row["logits_sha256"])
        if row["logits_sha256"] != reference:
            raise ValueError("Saved branch logits already disagree")
        completed.add(key)
    return completed, references


def run_sample(args, report, context, mode):
    source = ROOT / "scripts/benchmark_linux_branches.py"
    job = {"model_dir": str(args.model_dir.resolve()), "scratch": str(args.scratch.resolve()),
           "context": context, "mode": mode, "branches": report["settings"]["branches"]}
    result = subprocess.run([sys.executable, str(source), "--worker", json.dumps(job)],
                            capture_output=True, text=True, timeout=1800)
    if result.returncode:
        raise RuntimeError(result.stderr[-6000:])
    return json.loads(result.stdout)


def resume(args):
    report = json.loads(args.input.read_text())
    if report["status"] == "complete":
        print("Already complete; no samples replayed")
        return
    if report["status"] != "running":
        raise ValueError("Only a running report may be resumed")
    verify_inputs(report, args.model_dir)
    completed, references = completed_samples(report)
    report.setdefault("recoveries", []).append({"timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "completed_samples_preserved": len(completed),
        "controller_sha256": digest(Path(__file__).resolve())})
    for context in report["settings"]["contexts"]:
        for trial in range(report["settings"]["trials"]):
            for mode in MODES[trial % 4:] + MODES[:trial % 4]:
                if (context, trial, mode) in completed:
                    continue
                row = run_sample(args, report, context, mode)
                reference = references.setdefault(context, row["logits_sha256"])
                if row["status"] != "complete" or row["logits_sha256"] != reference:
                    raise RuntimeError("Resumed branch outputs differ")
                if report["runs"] and row["environment"] != report["runs"][0]["environment"]:
                    raise RuntimeError("GPU or framework environment changed after interruption")
                report["runs"].append(dict(context=context, trial=trial, mode=mode, **row))
                save(args.input, report)
                print(f"{context=} {trial=} {mode}: {row['wall_seconds']:.3f}s", flush=True)
    if "direct_read_ab" not in report:
        report["direct_read_ab"] = read_micro(args.scratch)
    report.update(status="complete", all_branch_logits_equal=True)
    save(args.input, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=Path("work/branch-kv"))
    resume(parser.parse_args())
