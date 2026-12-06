"""Reject missing evidence and source drift without hiding failed trials."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report_linux_budget import history_read_bytes, output_verdict, overhead_table, verify_matrix, verify_regression


class BudgetReportTests(unittest.TestCase):
    def test_recorded_worker_success_requires_zero_exit(self):
        data = self.report()
        data["worker_exit_status_recorded"] = True
        data["runs"][0].update(status="complete", exit_code=-11)
        with self.assertRaisesRegex(ValueError, "successful exit"):
            verify_matrix(data, [{"source.py": "expected"}])
        data["runs"][0]["exit_code"] = 0
        verify_matrix(data, [{"source.py": "expected"}])

    def test_overhead_keeps_parent_scope_and_missing_metrics_visible(self):
        data = {"runs": [{"status": "complete", "context": 2048, "sessions": 1,
                          "mode": "vllm", "wall_seconds": 2., "cpu_seconds_parent_only": .5,
                          "memory_after_parent_only": {"VmHWM_bytes": 20 * 2**20,
                                                       "Pss_bytes": 10 * 2**20}}]}
        row = overhead_table(data)[-1]
        self.assertIn("vllm（仅父进程）", row)
        self.assertIn("0.25 [0.25, 0.25]", row)
        self.assertTrue(row.endswith("— / — |"))
        del data["runs"][0]["cpu_seconds_parent_only"]
        self.assertIn("| — |", overhead_table(data)[-1])

    def test_history_read_delta_is_not_the_cumulative_counter(self):
        def metric(value):
            return [{"name": "kv_offload_tiering_read_bytes", "value": value,
                     "labels": {"tier": "1:LiteInferSSDTier"}}]
        case = {"cache_metrics_before": metric(100), "cache_metrics": metric(125)}
        self.assertEqual(history_read_bytes(case), 25)
        self.assertIsNone(history_read_bytes({"cache_metrics": metric(125)}))
        case["cache_metrics"] = metric(90)
        with self.assertRaisesRegex(ValueError, "reset"):
            history_read_bytes(case)

    def test_regression_requires_success_without_skips_and_frozen_sources(self):
        data = {"status": "complete", "tests_run": 96, "skipped": [], "failures": [],
                "errors": [], "source_sha256": {"source.py": "expected"}}
        verify_regression(data, [{"source.py": "expected"}])
        with self.assertRaisesRegex(ValueError, "sources"):
            verify_regression(data, [{"source.py": "changed"}])
        data["skipped"] = ["cuda"]
        with self.assertRaisesRegex(ValueError, "skipped"):
            verify_regression(data, [{"source.py": "expected"}])

    def report(self):
        return {"status": "complete", "executed_sources_unchanged": True,
                "native_library_unchanged": True, "source_sha256": {"source.py": "expected"},
                "settings": {"contexts": [2048], "sessions": [1], "trials": 2, "modes": ["tiered"]},
                "runs": [{"context": 2048, "sessions": 1, "trial": trial, "mode": "tiered",
                          "status": "error"} for trial in range(2)]}

    def test_failed_trials_are_valid_evidence_but_missing_trials_are_not(self):
        report = self.report()
        verify_matrix(report, [{"source.py": "expected"}])
        report["runs"].pop()
        with self.assertRaisesRegex(ValueError, "Missing"):
            verify_matrix(report, [{"source.py": "expected"}])

    def test_duplicate_trial_and_source_drift_fail(self):
        report = self.report()
        report["runs"][1] = deepcopy(report["runs"][0])
        with self.assertRaisesRegex(ValueError, "repeated"):
            verify_matrix(report, [{"source.py": "expected"}])
        with self.assertRaisesRegex(ValueError, "archived"):
            verify_matrix(self.report(), [{"source.py": "changed"}])

    def test_output_reference_is_separate_from_capacity(self):
        row = {"status": "complete", "mode": "tiered", "context": 32768,
               "sessions": 1, "generated_token_ids": [[1, 2]], "device_budget_pass": False}
        self.assertTrue(output_verdict(row, {(32768, 1): [[1, 2]]}))
        self.assertFalse(output_verdict(row, {(32768, 1): [[1, 3]]}))
        self.assertIsNone(output_verdict(row, {}))


if __name__ == "__main__":
    unittest.main()
