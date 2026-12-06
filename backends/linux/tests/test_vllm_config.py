"""Framework-independent validation of the pinned native vLLM recipe."""
import unittest
from pathlib import Path
from unittest import mock

from liteinfer_linux.vllm_config import VllmCPUOffload, VllmSSDOffload


class VllmConfigTests(unittest.TestCase):
    def test_ssd_uses_public_external_factory_and_bounded_disk(self):
        result = VllmSSDOffload(2**30, directory=Path("ssd"), disk_bytes=3 * 2**30).as_dict()
        extra = result["kv_connector_extra_config"]
        self.assertEqual(extra["spec_name"], "TieringOffloadingSpec")
        tier = extra["secondary_tiers"][0]
        self.assertEqual(tier["type"], "LiteInferSSDTier")
        self.assertEqual(tier["module_path"], "liteinfer_linux.vllm_ssd")
        self.assertEqual(tier["capacity_bytes"], 3 * 2**30)
        self.assertEqual(tier["io_backend"], "posix")
        self.assertTrue(tier["checksum"])
        self.assertEqual(tier["checksum_backend"], "auto")
        with self.assertRaises(ValueError):
            VllmSSDOffload(2**30, checksum_backend="invalid")
        with self.assertRaises(ValueError):
            VllmSSDOffload(2**30, checksum_backend="native")
        for value in (0, -1, True, 2.5):
            with self.assertRaises(ValueError):
                VllmSSDOffload(2**30, disk_bytes=value)

    def test_native_lru_arc_and_byte_budget(self):
        for policy in ("lru", "arc"):
            result = VllmCPUOffload(2**30, policy).as_dict()
            self.assertEqual(result["kv_connector"], "OffloadingConnector")
            self.assertEqual(result["kv_role"], "kv_both")
            extra = result["kv_connector_extra_config"]
            self.assertEqual(extra["cpu_bytes_to_use"], 2**30)
            self.assertEqual(extra["eviction_policy"], policy)

    def test_invalid_values_and_untested_versions_fail_explicitly(self):
        for value in (0, -1, True, 2.5):
            with self.assertRaises(ValueError):
                VllmCPUOffload(value)
        with self.assertRaises(ValueError):
            VllmCPUOffload(2**30, "reuse")
        with mock.patch("liteinfer_linux.vllm_config.version", return_value="0.33.0"):
            with self.assertRaisesRegex(RuntimeError, "0.34.0"):
                VllmCPUOffload(2**30).to_vllm()


if __name__ == "__main__":
    unittest.main()
