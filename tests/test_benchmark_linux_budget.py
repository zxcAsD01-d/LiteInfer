"""Guard the pinned vLLM metric schema and budget report correctness."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_linux_budget import parse_worker_result, settled_device_memory, storage_preflight, validate_outputs
from benchmark_vllm_budget import configure_cuda_headers, configure_workspace, engine_options, offload_options, output_metrics, replay_history
from benchmark_vllm_budget import configure_pinned_memory


class BudgetDriverTests(unittest.TestCase):
    def test_wsl_pinning_is_explicit_and_does_not_silently_override_environment(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            configure_pinned_memory({})
            self.assertNotIn("VLLM_WSL2_ENABLE_PIN_MEMORY", os.environ)
            for enabled in (True, False):
                configure_pinned_memory({"vllm_wsl_pin_memory": enabled})
                self.assertEqual(os.environ["VLLM_WSL2_ENABLE_PIN_MEMORY"], "1" if enabled else "0")
            for invalid in (1, "1", 0):
                with self.assertRaises(ValueError):
                    configure_pinned_memory({"vllm_wsl_pin_memory": invalid})

    def test_printed_success_cannot_hide_a_crashed_worker(self):
        lines = ['log output', 'BUDGET_RESULT: {"status": "complete", "value": 42}']
        result = parse_worker_result(lines, 0)
        self.assertEqual((result["status"], result["exit_code"], result["value"]), ("complete", 0, 42))
        result = parse_worker_result(lines, -11)
        self.assertEqual(result["status"], "worker_error")
        self.assertEqual(result["worker_reported_status"], "complete")
        self.assertEqual(result["exit_code"], -11)
        for invalid in ([], ["BUDGET_RESULT: []"], ["BUDGET_RESULT: invalid"]):
            self.assertEqual(parse_worker_result(invalid, 0)["status"], "worker_error")

    def test_workspace_tuning_is_explicit_and_validated(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            configure_workspace({})
            self.assertNotIn("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", os.environ)
            configure_workspace({"vllm_workspace_mib": 64})
            self.assertEqual(os.environ["VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE"], str(64 * 2**20))
            for value in (0, -1, True, 1.5):
                with self.assertRaises(ValueError):
                    configure_workspace({"vllm_workspace_mib": value})

    def test_history_metrics_window_excludes_churn_requests(self):
        metric = SimpleNamespace(first_token_ts=10., last_token_ts=10.5, first_token_latency=.1)
        output = SimpleNamespace(metrics=metric, outputs=[SimpleNamespace(token_ids=[1, 2, 3])],
                                 num_cached_tokens=64)
        engine, tokens = mock.Mock(), mock.Mock()
        engine.generate.return_value = [output]
        tokens.cpu.return_value.flatten.return_value.tolist.return_value = [3] * 32
        with mock.patch("benchmark_linux_inference.input_tokens", return_value=tokens), \
                mock.patch("benchmark_vllm_budget.cache_metrics",
                           side_effect=lambda e: [{"value": e.generate.call_count}]):
            result = replay_history(engine, None, [{"prompt_token_ids": [1] * 128}], None,
                                    {"context": 128, "history_churn": 1})
        cases = [result, result["variants"]["rollback"], result["variants"]["fork"]]
        self.assertEqual([c["cache_metrics_before"][0]["value"] for c in cases], [1, 3, 5])
        self.assertEqual([c["cache_metrics"][0]["value"] for c in cases], [2, 4, 6])

    def test_delayed_device_cleanup_must_reach_the_idle_target(self):
        with mock.patch("benchmark_linux_budget.time.sleep"):
            with mock.patch("benchmark_linux_budget.device_memory", side_effect=[310] * 8 + [13] * 8):
                self.assertEqual(settled_device_memory("smi", 13), (13, True))
            with mock.patch("benchmark_linux_budget.device_memory", return_value=310):
                self.assertEqual(settled_device_memory("smi", 13, timeout=0), (310, False))

    def test_explicit_attention_backend_is_recorded_without_changing_dtype(self):
        job = {"model_dir": "/model", "budget_mib": 2048, "headroom_mib": 384,
               "context": 2048, "new_tokens": 8, "sessions": 1, "prefill_chunk": 256,
               "mode": "vllm", "vllm_attention_backend": "TRITON_ATTN"}
        options = engine_options(job, 8 * 2**30)
        self.assertEqual(options["attention_config"], {"backend": "TRITON_ATTN"})
        self.assertEqual(options["dtype"], "bfloat16")
        job["vllm_kv_mib"] = 256
        self.assertEqual(engine_options(job, 8 * 2**30)["kv_cache_memory_bytes"], 256 * 2**20)
        job["vllm_attention_backend"] = "auto"
        self.assertNotIn("attention_config", engine_options(job, 8 * 2**30))

    def test_disk_preflight_reserves_possible_backing_copies(self):
        job = {"mode": "tiered", "context": 32768, "new_tokens": 8, "sessions": 1,
               "pool_mib": 256, "cpu_mib": 2048, "disk_mib": 3072, "resize_mib": [0]}
        model = {"num_hidden_layers": 28, "num_key_value_heads": 8, "head_dim": 128}
        self.assertEqual(storage_preflight(job, model, 2500 * 2**20)["status"], "insufficient_disk")
        job["disk_mib"] = 2048
        self.assertIsNone(storage_preflight(job, model, 2500 * 2**20))
        job["sessions"] = 4
        self.assertEqual(storage_preflight(job, model, 2500 * 2**20)["status"], "insufficient_capacity")

    def test_pinned_metric_clock_domains(self):
        metrics = SimpleNamespace(first_token_ts=10.0, last_token_ts=10.5,
                                  first_token_latency=0.125, arrival_time=1000000.0)
        output = SimpleNamespace(metrics=metrics, outputs=[SimpleNamespace(token_ids=[1, 2, 3])],
                                 num_cached_tokens=64)
        measured = output_metrics([output])
        self.assertEqual(measured["decode_tokens_per_s"], 4)
        self.assertEqual(measured["ttft_ms_by_session"], [125])
        self.assertEqual(measured["num_cached_tokens"], [64])

    def test_offload_serialization_uses_public_dataclass_fields(self):
        config = SimpleNamespace(kv_connector="OffloadingConnector", kv_role="kv_both",
                                 kv_connector_extra_config={"cpu_bytes_to_use": 1024})
        self.assertEqual(offload_options({"kv_transfer_config": config})[
            "kv_connector_extra_config"], {"cpu_bytes_to_use": 1024})
        self.assertIsNone(offload_options({}))

    def test_larger_budget_reference_can_validate_hf_outputs(self):
        rows = [{"mode": mode, "context": 32768, "sessions": 1, "status": "complete",
                 "generated_token_ids": [[1, 2]]} for mode in ("hf_reference", "tiered")]
        validate_outputs({"runs": rows})
        self.assertTrue(rows[1]["same_engine_gpu_output_equal"])
        rows[1]["generated_token_ids"] = [[1, 3]]
        validate_outputs({"runs": rows})
        self.assertEqual(rows[1]["status"], "output_mismatch")

    def test_cuda_workaround_never_exposes_old_runtime_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = [Path(name) for name in ("curand.h", "curand_kernel.h", "cuda_runtime.h")]
            for path in files:
                (root / path).write_text(path.name)
            distribution = SimpleNamespace(metadata={"Name": "nvidia-curand-cu13"}, files=files,
                                           locate_file=lambda path: root / path)
            with mock.patch("benchmark_vllm_budget.metadata.distributions", return_value=[distribution]):
                with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": directory}, clear=True):
                    self.assertEqual(configure_cuda_headers(), 2)
                    exposed = Path(os.environ["CPATH"])
                    self.assertTrue((exposed / "curand.h").is_file())
                    self.assertFalse((exposed / "cuda_runtime.h").exists())
                    self.assertEqual(configure_cuda_headers(), 2)
                    self.assertEqual(os.environ["CPATH"], str(exposed))


if __name__ == "__main__":
    unittest.main()
