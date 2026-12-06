"""Reject missing trials, mixed revisions and false hot-path evidence."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from report_linux_tiered import execution_sources, snapshot_sources, verify_sources
from report_linux_tiered_hotpath import AUDIT, SNAPSHOT, SNAPSHOT_SHA256, STEM, collect, render


class HotpathReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = ROOT / "benchmarks"
        cls.data = {STEM.format(s, v): json.loads((cls.directory / STEM.format(s, v)).read_text())
                    for s in ("decode", "branches") for v in ("hotpath", "b9d7852")}

    def test_complete_interleaved_evidence_and_table(self):
        groups, reports = collect(self.directory)
        self.assertEqual(sum(len(rows) for rows in groups.values()), 85)
        self.assertEqual(len(reports), 4)
        self.assertEqual(render(self.directory), (ROOT / "docs/linux-tiered-hotpath-performance.md").read_text())

    def test_corrupt_comparisons_are_rejected(self):
        def corrupt_tables(data):
            row = next(r for r in data["runs"] if r["mode"] == "tiered_hot")
            row["cache"]["sessions"][0]["page_table_hits"] = -1
        cases = {
            "missing_trial": ("hotpath", lambda d: d["runs"].pop()),
            "old_duplicate": ("b9d7852", lambda d: d["runs"].append(copy.deepcopy(d["runs"][0]))),
            "old_output": ("b9d7852", lambda d: d["runs"][0]["generated_token_ids"][0].__setitem__(0, -1)),
            "old_budget": ("b9d7852", lambda d: d["settings"].__setitem__("cpu_mib", 64)),
            "driver": ("hotpath", lambda d: d.__setitem__("driver_sha256", "0" * 64)),
            "library": ("b9d7852", lambda d: d.__setitem__("native_library_sha256", "0" * 64)),
            "timestamp": ("b9d7852", lambda d: d.__setitem__("timestamp_utc", "different run")),
            "source": ("hotpath", lambda d: d["source_sha256"].__setitem__(next(iter(execution_sources(d))), "0" * 64)),
            "coverage": ("b9d7852", lambda d: d["source_sha256"].pop(next(iter(execution_sources(d))))),
            "failed": ("b9d7852", lambda d: d["runs"][0].__setitem__("status", "error")),
            "table_telemetry": ("hotpath", corrupt_tables),
        }
        with tempfile.TemporaryDirectory() as directory:
            for name, (variant, mutate) in cases.items():
                with self.subTest(case=name):
                    data = copy.deepcopy(self.data)
                    mutate(data[STEM.format("decode", variant)])
                    for file, value in data.items():
                        (Path(directory) / file).write_text(json.dumps(value))
                    with mock.patch("report_linux_tiered_hotpath.validate_audit") as audit:
                        with self.assertRaises(ValueError):
                            collect(Path(directory))
                        audit.assert_not_called()

    def test_postrun_digests_and_completion_are_required(self):
        original = json.loads((self.directory / AUDIT).read_text())
        cases = {
            "status": lambda d: d.__setitem__("status", "invalid"),
            "source": lambda d: d.__setitem__("all_recorded_source_hashes_match", False),
            "model": lambda d: d["model_files_sha256"].__setitem__("config.json", "0" * 64),
            "native": lambda d: d.__setitem__("native_library_sha256", "0" * 64),
            "driver": lambda d: d.__setitem__("driver_sha256", "0" * 64),
            "rows": lambda d: d["report_rows"].__setitem__(STEM.format("decode", "hotpath"), 29),
            "digest": lambda d: d["report_sha256"].__setitem__(STEM.format("decode", "hotpath"), "0" * 64),
            "timestamp": lambda d: d.__setitem__("timestamp_utc", "2000-01-01T00:00:00+00:00"),
        }
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            for name in self.data:
                (target / name).write_bytes((self.directory / name).read_bytes())
            for name, mutate in cases.items():
                with self.subTest(case=name):
                    audit = copy.deepcopy(original)
                    mutate(audit)
                    (target / AUDIT).write_text(json.dumps(audit))
                    with self.assertRaises(ValueError):
                        collect(target)
            (target / AUDIT).write_bytes((self.directory / AUDIT).read_bytes())
            path = target / STEM.format("decode", "hotpath")
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                collect(target)

    def test_regression_has_no_skips_and_matches_executed_snapshot(self):
        path = ROOT / "benchmarks/linux-tiered-regression-hotpath-5070-20261206.json"
        data = json.loads(path.read_text())
        self.assertEqual(data["status"], "complete")
        self.assertEqual(data["tests_run"], 67)
        for name in ("skipped", "failures", "errors"):
            self.assertEqual(data[name], [])
        self.assertEqual(data["lifecycle_stress"]["lifecycle_operations"], 1000000)
        verify_sources(data, sources=snapshot_sources(SNAPSHOT, SNAPSHOT_SHA256))

    def test_current_check_cannot_be_replaced_with_an_archive_check(self):
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch("report_linux_tiered.ROOT", Path(directory)):
                with self.assertRaises(ValueError):
                    collect(self.directory, check_current=True)
            script = Path(directory) / "scripts/benchmark_linux_tiered_compare.py"
            script.parent.mkdir()
            script.write_text("changed driver")
            with mock.patch("report_linux_tiered_hotpath.ROOT", Path(directory)):
                with self.assertRaises(ValueError):
                    collect(self.directory, check_current=True)


if __name__ == "__main__":
    unittest.main()
