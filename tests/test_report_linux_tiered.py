"""Reject incomplete or inconsistent published tiered-cache evidence."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from report_linux_tiered import execution_sources, read, render


class TieredReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = [ROOT / f"benchmarks/linux-tiered-{s}-5070-20261206.json"
                     for s in ("decode", "branches")]
        cls.decode = json.loads(cls.paths[0].read_text())

    def test_complete_evidence_and_regenerated_table(self):
        self.assertEqual(sum(len(read(p, True)[0]["runs"]) for p in self.paths), 55)
        self.assertEqual(render(self.paths, True), (ROOT / "docs/linux-tiered-performance.md").read_text())

    def test_damaged_samples_are_rejected(self):
        mutations = {
            "missing": lambda d: d["runs"].pop(),
            "duplicate": lambda d: d["runs"].append(copy.deepcopy(d["runs"][0])),
            "missing_mode": lambda d: d["settings"]["modes"].pop(),
            "different_output": lambda d: d["runs"][0]["generated_token_ids"][0].__setitem__(0, -1),
            "nan_time": lambda d: d["runs"][0].__setitem__("wall_seconds", float("nan")),
            "negative_cpu": lambda d: d["runs"][0].__setitem__("cpu_seconds", -1),
            "fake_rate": lambda d: d["runs"][0].__setitem__("decode_tokens_per_s", 1e9),
            "environment": lambda d: d["runs"][0]["environment"].__setitem__("gpu", "different"),
            "source": lambda d: d["source_sha256"].__setitem__(next(iter(execution_sources(d))), "0" * 64),
            "missing_weights": lambda d: d.__setitem__("model_files_sha256", {"config.json": "0" * 64}),
            "missing_steps": lambda d: d["runs"][0]["decode_step_ms"].pop(),
            "validation": lambda d: d["runs"][0]["validation"].__setitem__("all_logits_bitwise_equal", False),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            for name, mutate in mutations.items():
                with self.subTest(name=name):
                    data = copy.deepcopy(self.decode)
                    mutate(data)
                    path.write_text(json.dumps(data))
                    with self.assertRaises(ValueError):
                        read(path, True)

    def test_budget_backend_and_drain_evidence_are_required(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            for key, value in (("cpu_pool_bytes", 2**40), ("pending_tasks", 1),
                               ("direct_io", 1), ("io_backend", "posix"), ("read_bytes", 0)):
                with self.subTest(key=key):
                    data = copy.deepcopy(self.decode)
                    row = next(r for r in data["runs"] if r["mode"] == "tiered_constrained")
                    row["cache"]["stores"][0][key] = value
                    path.write_text(json.dumps(data))
                    with self.assertRaises(ValueError):
                        read(path, False)

    def test_cross_report_fingerprints_must_match(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "different.json"
            data = copy.deepcopy(self.decode)
            data["native_library_sha256"] = "0" * 64
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                render([path, self.paths[1]], False)

    def test_regression_and_profile_evidence(self):
        regression = json.loads((ROOT / "benchmarks/linux-tiered-regression-5070-20261206.json").read_text())
        self.assertEqual(regression["status"], "complete")
        self.assertEqual(regression["tests_run"], 64)
        for key in ("skipped", "failures", "errors"):
            self.assertEqual(regression[key], [])
        self.assertEqual(regression["lifecycle_stress"]["lifecycle_operations"], 1000000)
        for name, expected in execution_sources(regression).items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), expected, name)
        profile = json.loads((ROOT / "benchmarks/linux-tiered-profile-5070-20261206.json").read_text())
        self.assertEqual(profile["status"], "complete")
        self.assertGreater(profile["cuda_trace_event_count"], 0)

    def test_patch_restores_before_sources(self):
        before = [json.loads((ROOT / f"benchmarks/linux-tiered-{s}-before-admission-5070-20261206.json").read_text())
                  for s in ("decode", "branches")]
        self.assertEqual(before[0]["source_sha256"], before[1]["source_sha256"])
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            for name in execution_sources(before[0]):
                destination = target / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, destination)
            subprocess.run(["git", "apply",
                            str(ROOT / "benchmarks/patches/tiered-before-admission.patch")],
                           cwd=target, check=True, capture_output=True, text=True)
            for name, expected in execution_sources(before[0]).items():
                self.assertEqual(hashlib.sha256((target / name).read_bytes()).hexdigest(), expected, name)


if __name__ == "__main__":
    unittest.main()
