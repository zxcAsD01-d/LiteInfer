#!/usr/bin/env python3
"""Interleave frozen old/new tiered workers and current framework baselines."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys

from benchmark_linux_inference import ROOT, digest, save
from benchmark_linux_tiered import MODES

BASELINE_MODES = ("tiered_hot", "tiered_constrained", "tiered_direct")


def source_hashes(root: Path) -> dict[str, str]:
    backend = root / "backends/linux"
    paths = list(backend.rglob("*.py")) + list(backend.rglob("*.c"))
    paths += [root / "scripts" / name for name in ("benchmark_linux_tiered.py",
              "benchmark_linux_inference.py", "build_linux_native.py")]
    return {str(p.relative_to(root)): digest(p) for p in sorted(paths)
            if not p.name.startswith("._")}


def make_reports(args, reference: dict, common: dict) -> dict:
    reports = {}
    for scenario in ("decode", "branches"):
        for variant, root in (("b9d7852", args.baseline_root), ("hotpath", ROOT)):
            modes = list(BASELINE_MODES) if variant == "b9d7852" else list(MODES)
            if scenario == "branches" and "dynamic_cpu_offload" in modes:
                modes.remove("dynamic_cpu_offload")
            settings = {**reference["settings"], "modes": modes, "scenarios": [scenario]}
            reports[(scenario, variant)] = {**common, "schema": 1, "status": "running",
                "source_sha256": source_hashes(root), "settings": settings, "runs": []}
    return reports


def run_worker(root: Path, job: dict) -> dict:
    command = [sys.executable, str(root / "scripts/benchmark_linux_tiered.py"),
               "--worker", json.dumps(job)]
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired as error:
        return {"status": "error", "error": str(error)}
    if process.returncode:
        return {"status": "error", "exit_code": process.returncode, "stderr": process.stderr[-10000:]}
    try:
        return json.loads(process.stdout)
    except json.JSONDecodeError as error:
        return {"status": "error", "error": str(error), "stdout": process.stdout[-10000:]}


def output_path(args, key: tuple[str, str]) -> Path:
    scenario, variant = key
    return args.output_dir / f"linux-tiered-{scenario}-{variant}-5070-20261206.json"


def tasks_for(reports: dict, scenario: str, trial: int) -> list[tuple[str, str]]:
    variants = ("hotpath", "b9d7852") if trial % 2 == 0 else ("b9d7852", "hotpath")
    tasks = [(mode, variant) for mode in MODES for variant in variants
             if mode in reports[(scenario, variant)]["settings"]["modes"]]
    offset = trial % len(tasks)
    return tasks[offset:] + tasks[:offset]


def execute(args, reports: dict) -> None:
    for scenario in ("decode", "branches"):
        signature = None
        for trial in range(5):
            for mode, variant in tasks_for(reports, scenario, trial):
                key = (scenario, variant)
                data = reports[key]
                root = args.baseline_root if variant == "b9d7852" else ROOT
                job = {**data["settings"], "scenario": scenario, "context": 2048, "mode": mode,
                    "model_dir": str(args.model_dir), "native_library": str(args.native_library),
                    "scratch": str(args.output_dir / "scratch" / variant)}
                row = {"scenario": scenario, "context": 2048, "trial": trial, "mode": mode,
                       **run_worker(root, job)}
                if row["status"] == "complete":
                    actual = (row["validation"]["logits_sha256"],
                              row.get("generated_token_ids", row.get("logits_sha256")))
                    if signature is None:
                        signature = actual
                    if actual != signature:
                        row.update(status="invalid", error="Old/new/framework outputs differ")
                data["runs"].append(row)
                save(output_path(args, key), data)
                print(f"{scenario} {trial} {variant} {mode}: {row['status']} {row.get('wall_seconds')}", flush=True)


def prepare_reports(args, reference: dict) -> dict:
    model_hashes = {p.name: digest(p) for p in sorted(args.model_dir.glob("*"))
                    if p.is_file() and p.suffix in (".json", ".safetensors")}
    if model_hashes != reference["model_files_sha256"]:
        raise ValueError("Pinned model files differ from the reference report")
    common = {k: reference[k] for k in ("model_id", "revision", "scope")}
    common.update(timestamp_utc=datetime.now(timezone.utc).isoformat(), kernel=platform.release(),
        python=platform.python_version(), native_library_sha256=digest(args.native_library),
        model_files_sha256=model_hashes, driver_sha256=digest(Path(__file__)),
        ordering="One process per row; interleaved old/new; alternate pair order and rotate modes")
    return make_reports(args, reference, common)


def finalize(args, reports: dict) -> None:
    driver_unchanged = digest(Path(__file__)) == next(iter(reports.values()))["driver_sha256"]
    for key, report in reports.items():
        root = args.baseline_root if key[1] == "b9d7852" else ROOT
        unchanged = source_hashes(root) == report["source_sha256"] and driver_unchanged
        unchanged &= digest(args.native_library) == report["native_library_sha256"]
        complete = len(report["runs"]) == 5 * len(report["settings"]["modes"])
        report["status"] = "complete" if unchanged and complete and all(
            row["status"] == "complete" for row in report["runs"]) else "invalid"
        save(output_path(args, key), report)
    if any(report["status"] != "complete" for report in reports.values()):
        raise RuntimeError("Benchmark failed validation or executed files changed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--native-library", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    for name, path in vars(args).items():
        setattr(args, name, path.resolve())
    reference = json.loads(args.reference_report.read_text())
    if reference["status"] != "complete" or reference["settings"]["contexts"] != [2048]:
        parser.error("Require the completed 2K reference report")
    reports = prepare_reports(args, reference)
    for key in reports:
        if output_path(args, key).exists():
            raise FileExistsError(output_path(args, key))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    execute(args, reports)
    finalize(args, reports)


if __name__ == "__main__":
    main()
