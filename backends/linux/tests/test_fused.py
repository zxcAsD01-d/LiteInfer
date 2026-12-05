from importlib.util import find_spec
import unittest

import numpy as np
import torch


@unittest.skipUnless(torch.cuda.is_available() and find_spec("triton"), "CUDA and Triton required")
class FusedTests(unittest.TestCase):
    def test_eviction_protects_all_inflight_hits(self):
        from liteinfer_linux.fused import FusedGpuPager
        source = torch.arange(100 * 1537, dtype=torch.float32).reshape(100, 1537)
        for capacity in (16, 24, 100):
            pager = FusedGpuPager(source, 16, capacity)
            rng = np.random.default_rng(10)
            for _ in range(40):
                keys = rng.choice(100, 16, replace=False).astype(np.int64)
                actual = pager.fetch(keys).cpu()
                self.assertTrue(torch.equal(actual, source[torch.from_numpy(keys)]))
                self.assertLessEqual(np.count_nonzero(pager.policy.table >= 0), capacity)
                self.assertEqual(len(np.unique(pager.policy.table[keys])), 16)

    def test_all_hit_and_all_miss(self):
        from liteinfer_linux.fused import FusedGpuPager
        source = torch.randn(32, 256, dtype=torch.bfloat16)
        pager = FusedGpuPager(source, 16, 16)
        for keys in (np.arange(16), np.arange(16), np.arange(16, 32)):
            self.assertTrue(torch.equal(pager.fetch(keys).cpu(), source[keys]))
        self.assertEqual(pager.hits, 16)
        self.assertEqual(pager.loaded, 32)

    def test_invalid_requests_fail_before_state_changes(self):
        from liteinfer_linux.fused import FusedGpuPager
        with self.assertRaises(ValueError):
            FusedGpuPager(torch.empty(32, 8), 16, 8)
        pager = FusedGpuPager(torch.empty(32, 8), 16, 16)
        for keys in (np.zeros(16, dtype=np.int64), np.arange(16) + 32, np.arange(8)):
            with self.assertRaises(ValueError):
                pager.policy.plan(keys)
        self.assertTrue(np.all(pager.policy.table == -1))
        with self.assertRaises(ValueError):
            pager.fetch(np.arange(8))
        with self.assertRaises(RuntimeError):
            pager.fetch(np.arange(16))

    def test_three_tiers_keep_all_values_during_session_switches(self):
        from pathlib import Path
        import tempfile
        from liteinfer_linux.geometry import Geometry
        from liteinfer_linux.storage import NativeStore, library
        from liteinfer_linux.tiered import TieredKvPager
        path = Path("work/native/libliteinfer_store.so")
        if not path.is_file():
            self.skipTest("Native store required")
        geometry = Geometry(2, 128, 4, 64)
        source = torch.randn(128, geometry.elements_per_group, dtype=torch.bfloat16)
        manifest = np.arange(128, dtype=np.uint64) | np.uint64(7 << 32)
        lib = library(path)
        with tempfile.TemporaryDirectory() as temporary:
            payload = Path(temporary) / "payload.bin"
            payload.write_bytes(source.view(torch.uint8).numpy().tobytes())
            with NativeStore(lib, payload, manifest, geometry.bytes_per_group, 32, True,
                             uring=bool(lib.li_uring_compiled() and lib.li_uring_probe() == 0)) as store:
                pager = TieredKvPager(store, manifest, geometry, 24)
                for step in range(32):
                    keys = np.random.default_rng(step).choice(128, 16, replace=False).astype(np.int64)
                    self.assertTrue(torch.equal(pager.fetch(keys).cpu(), source[keys]))
                self.assertGreater(pager.hits, 0)
                self.assertGreater(pager.io_totals["read_bytes"], 0)
