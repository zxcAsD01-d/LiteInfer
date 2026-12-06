"""SSD capacity pressure must not discard the only valid KV copy."""
from dataclasses import replace
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

import torch

from liteinfer_linux.cache_config import BlockIdentity, TieredCacheConfig
from liteinfer_linux.managed_store import ManagedPageStore


class DiskReclaimTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.identity = BlockIdentity("scope", "sequence", 0, 0, 64, "uint8", (4096,))

    def store(self, cpu=4, disk=2, gpu=0, device="cpu"):
        config = TieredCacheConfig(Path(self.directory.name), gpu_bytes=gpu * 4096,
            cpu_bytes=cpu * 4096 + 4095, io_bytes=4 * 4096 + 4095,
            disk_bytes=disk * 4096, high_watermark=1.0, low_watermark=0.75,
            max_pages=32, io_backend="posix")
        store = ManagedPageStore(config, 4096, torch.device(device))
        self.addCleanup(store.close)
        return store

    def put(self, store, index):
        return store.put(replace(self.identity, sequence=str(index)),
                         torch.full((4096,), index, dtype=torch.uint8))

    def test_recycles_only_resident_duplicate_and_bumps_generation(self):
        store = self.store()
        a, b = self.put(store, 1), self.put(store, 2)
        store.flush()
        old = store._pages[a].disk
        self.assertEqual(store.host_page(a)[0].item(), 1)
        c = self.put(store, 3)
        store._spill([(c, store._pages[c])])
        store.drain()
        self.assertIsNone(store._pages[a].disk)
        self.assertEqual(store._pages[c].disk[0], old[0])
        self.assertGreater(store._pages[c].disk[1], old[1])
        for ref, value in ((a, 1), (b, 2), (c, 3)):
            self.assertTrue(torch.all(store.host_page(ref) == value))
        self.assertEqual(store.stats()["disk_copy_reclaims"], 1)

    def test_pending_write_slot_cannot_be_reclaimed(self):
        store = self.store(disk=1)
        a, b = self.put(store, 1), self.put(store, 2)
        allowed = threading.Event()
        self.addCleanup(allowed.set)
        transfer = store._io._transfer

        def delayed(*args):
            if not allowed.wait(5):
                raise TimeoutError("Test did not release write")
            return transfer(*args)

        with mock.patch.object(store._io, "_transfer", side_effect=delayed):
            store._spill([(a, store._pages[a])])
            with self.assertRaisesRegex(MemoryError, "no resident duplicate"):
                store._spill([(b, store._pages[b])])
            self.assertIsNotNone(store._pages[a].disk)
            allowed.set()
            store.drain()
        self.assertTrue(torch.all(store.host_page(a) == 1))

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA validation host")
    def test_gpu_resident_copy_survives_ssd_reuse_and_later_demotion(self):
        store = self.store(gpu=2, device="cuda:0")
        a, b = self.put(store, 1), self.put(store, 2)
        store.flush()
        source = store.host_page(a)
        store.promote(a, source, set())
        store._drop_cpu(store._pages[a])
        self.assertIsNotNone(store._pages[a].gpu)
        c = self.put(store, 3)
        store._demote_gpu(c, store._pages[c])
        store._spill([(c, store._pages[c])])
        store.drain()
        self.assertIsNone(store._pages[a].disk)
        store._demote_gpu(a, store._pages[a])
        for ref, value in ((a, 1), (b, 2), (c, 3)):
            self.assertTrue(torch.all(store.host_page(ref) == value))

    def test_failed_large_batch_never_recycles_its_own_reserved_slot(self):
        store = self.store(disk=1)
        a = self.put(store, 1)
        store.flush()
        store.host_page(a)
        b, c = self.put(store, 2), self.put(store, 3)
        with self.assertRaises(MemoryError):
            store._spill([(b, store._pages[b]), (c, store._pages[c])])
        self.assertIsNone(store._pages[b].disk)
        self.assertIsNone(store._pages[c].disk)
        self.assertEqual(store._disk_free, [0])
        for ref, value in ((a, 1), (b, 2), (c, 3)):
            self.assertTrue(torch.all(store.host_page(ref) == value))

    def test_watermark_eviction_clamps_before_actual_capacity_failure(self):
        store = self.store(cpu=3, disk=1)
        refs = [self.put(store, value) for value in (1, 2, 3, 4)]
        store.drain()
        for ref, value in zip(refs, (1, 2, 3, 4)):
            self.assertTrue(torch.all(store.host_page(ref) == value))
        with self.assertRaisesRegex(MemoryError, "capacity exhausted"):
            self.put(store, 5)
        for ref, value in zip(refs, (1, 2, 3, 4)):
            self.assertTrue(torch.all(store.host_page(ref) == value))
        self.assertGreater(store.stats()["cpu_eviction_budget_clamps"], 0)

    def test_flush_requires_space_for_every_live_page(self):
        store = self.store(disk=1)
        refs = [self.put(store, value) for value in (1, 2)]
        with self.assertRaisesRegex(MemoryError, "complete flush snapshot"):
            store.flush()
        self.assertEqual(store.stats()["written_bytes"], 0)
        self.assertTrue(all(store._pages[ref].cpu is not None for ref in refs))


if __name__ == "__main__":
    unittest.main()
