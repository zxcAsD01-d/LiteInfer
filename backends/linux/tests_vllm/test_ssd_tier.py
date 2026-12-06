"""Exercise the real pinned vLLM extension contracts, without a GPU engine."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from vllm.v1.kv_offload.base import LookupResult, ReqContext
from vllm.v1.kv_offload.tiering.base import TransferJob
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory

from liteinfer_linux.vllm_config import VllmSSDOffload


class SSDTierContractTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        recipe = VllmSSDOffload(4096 * 4, directory=Path(self.directory.name), disk_bytes=4096 * 3)
        config = recipe.to_vllm().kv_connector_extra_config["secondary_tiers"][0]
        self.data = bytearray(4096 * 4)
        primary = memoryview(self.data).cast("B", [4, 4096])
        self.tier = SecondaryTierFactory.create_secondary_tier(config, primary, SimpleNamespace())
        self.addCleanup(self.tier.shutdown)
        self.context = ReqContext(req_id="agent-1")

    def job(self, job_id, keys, chunks, load=False):
        return TransferJob(job_id, keys, np.array(chunks, dtype=np.int64), load, self.context)

    def test_factory_async_completion_and_cross_request_reuse(self):
        self.data[:4096] = b"A" * 4096
        self.tier.submit_store(self.job(1, [b"model/layout/prefix"], [0]))
        self.tier.drain_jobs()
        self.assertTrue(self.tier.has_pending_work())
        self.assertTrue(list(self.tier.get_finished_jobs())[0].success)
        next_request = ReqContext(req_id="agent-2")
        self.tier.on_new_request(next_request)
        self.assertEqual(self.tier.lookup(b"model/layout/prefix", next_request), LookupResult.HIT)
        self.tier.submit_load(self.job(2, [b"model/layout/prefix"], [3], True))
        self.tier.drain_jobs()
        self.assertTrue(list(self.tier.get_finished_jobs())[0].success)
        self.assertEqual(self.data[3 * 4096:], b"A" * 4096)

    def test_invalid_chunk_is_failed_without_writing_primary(self):
        self.tier.submit_load(self.job(1, [b"missing"], [4], True))
        result = list(self.tier.get_finished_jobs())
        self.assertEqual(len(result), 1)
        self.assertFalse(result[0].success)
        self.assertEqual(self.data, bytearray(4096 * 4))

    def test_shutdown_keeps_safe_completed_results(self):
        self.tier.submit_store(self.job(1, [b"prefix"], [0]))
        self.tier.shutdown()
        self.assertTrue(list(self.tier.get_finished_jobs())[0].success)


if __name__ == "__main__":
    unittest.main()
