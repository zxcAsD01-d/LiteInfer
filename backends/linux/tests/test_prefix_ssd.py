"""SSD prefix ownership, eviction, corruption and bounded-admission tests."""
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from liteinfer_linux.prefix_ssd import PrefixSSD


class PrefixSSDTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.cache = self.make_cache()

    def make_cache(self, capacity=3, depth=4, backend="posix", library=None, workers=1):
        cache = PrefixSSD(Path(self.directory.name), capacity * 4096, 4096,
                          depth=depth, backend=backend, library=library, workers=workers)
        self.addCleanup(cache.close)
        return cache

    @staticmethod
    def buffers(*values):
        return [memoryview(bytearray([value]) * 4096) for value in values]

    def store(self, keys=(b"a", b"b", b"c"), values=(11, 22, 33), job=1):
        self.cache.submit_store(job, keys, self.buffers(*values))
        result = self.cache.poll(wait=True)
        self.assertEqual(len(result), 1)
        self.assertTrue(result[0].success, result[0].error)

    def test_scattered_load_and_deduplicated_store(self):
        self.store()
        output = self.buffers(0, 0, 0)
        self.cache.submit_load(2, [b"c", b"a", b"b"], output)
        self.assertTrue(self.cache.poll(wait=True)[0].success)
        self.assertEqual([bytes(view) for view in output], [bytes([n]) * 4096 for n in (33, 11, 22)])
        self.cache.submit_store(3, [b"a", b"b"], self.buffers(11, 22))
        self.assertEqual(self.cache.poll()[0].transfer_bytes, 0)
        self.assertEqual(self.cache.stats()["write_bytes"], 3 * 4096)

    def test_parallel_workers_use_disjoint_leased_slots(self):
        cache = self.make_cache(capacity=4, workers=4)
        barrier = threading.Barrier(4)
        original = cache._io._transfer

        def concurrent(*args):
            barrier.wait(timeout=5)
            return original(*args)

        with mock.patch.object(cache._io, "_transfer", side_effect=concurrent):
            for index in range(4):
                cache.submit_store(index, [bytes([index])], self.buffers(index + 1))
            self.assertTrue(all(row.success for row in cache.poll(wait=True)))
        output = self.buffers(0, 0, 0, 0)
        cache.submit_load(10, [bytes([index]) for index in (3, 1, 0, 2)], output)
        self.assertTrue(cache.poll(wait=True)[0].success)
        self.assertEqual([view[0] for view in output], [4, 2, 1, 3])

    def test_lru_eviction_and_reused_generation(self):
        self.store()
        self.assertEqual(self.cache.lookup(b"a"), "hit")
        self.store((b"d",), (44,), 2)
        self.assertEqual(self.cache.lookup(b"b"), "miss")
        self.assertEqual(self.cache.lookup(b"a"), "hit")
        self.assertEqual(self.cache.stats()["evictions"], 1)
        self.assertEqual(max(self.cache._generations), 2)

    def hold_io(self):
        gate = threading.Event()
        original = self.cache._io._transfer

        def blocked(*args):
            if not gate.wait(5):
                raise TimeoutError("Test I/O gate was not released")
            return original(*args)

        patcher = mock.patch.object(self.cache._io, "_transfer", side_effect=blocked)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(gate.set)
        return gate

    def test_pending_write_is_retry_and_not_evictable(self):
        gate = self.hold_io()
        self.cache.submit_store(1, [b"a", b"b", b"c"], self.buffers(1, 2, 3))
        self.assertEqual(self.cache.lookup(b"a"), "retry")
        with self.assertRaises(KeyError):
            self.cache.submit_load(2, [b"a"], self.buffers(0))
        with self.assertRaises(BlockingIOError):
            self.cache.submit_store(3, [b"d"], self.buffers(4))
        gate.set()
        self.assertTrue(self.cache.poll(wait=True)[0].success)

    def test_pending_read_pins_slot_until_completion(self):
        self.store()
        gate = self.hold_io()
        output = self.buffers(0, 0, 0)
        self.cache.submit_load(2, [b"a", b"b", b"c"], output)
        with self.assertRaises(BlockingIOError):
            self.cache.submit_store(3, [b"d"], self.buffers(4))
        gate.set()
        self.cache.drain()
        self.assertTrue(self.cache.has_pending_work())
        self.assertTrue(self.cache.poll()[0].success)
        self.assertEqual([view[0] for view in output], [11, 22, 33])

    def test_failed_write_is_a_miss_and_releases_capacity(self):
        with mock.patch.object(self.cache._io, "_transfer", side_effect=OSError("injected write")):
            self.cache.submit_store(1, [b"a"], self.buffers(1))
            result = self.cache.poll(wait=True)[0]
        self.assertFalse(result.success)
        self.assertIn("injected write", result.error)
        self.assertEqual(self.cache.lookup(b"a"), "miss")
        self.assertEqual(self.cache.stats()["blocks"], 0)
        self.store()

    def test_failed_read_invalidates_without_recycling_early(self):
        self.store()
        with mock.patch.object(self.cache._io, "_transfer", side_effect=OSError("injected read")):
            self.cache.submit_load(2, [b"a"], self.buffers(0))
            self.assertFalse(self.cache.poll(wait=True)[0].success)
        self.assertEqual(self.cache.lookup(b"a"), "miss")
        self.assertEqual(self.cache.stats()["failed_jobs"], 1)

    def test_checksum_corruption_is_not_a_successful_hit(self):
        self.store()
        offset = self.cache._entries[b"a"].slot * 4096
        os.pwrite(self.cache._io._file.fileno(), b"X", offset)
        self.cache.submit_load(2, [b"a"], self.buffers(0))
        result = self.cache.poll(wait=True)[0]
        self.assertFalse(result.success)
        self.assertEqual(result.error, "SSD checksum mismatch")
        self.assertEqual(self.cache.lookup(b"a"), "miss")
        self.assertEqual(self.cache.stats()["checksum_failures"], 1)

    def test_unread_completions_bound_admission(self):
        cache = self.make_cache(depth=1)
        cache.submit_store(1, [b"a"], self.buffers(1))
        cache.drain()
        with self.assertRaises(BlockingIOError):
            cache.submit_store(2, [b"b"], self.buffers(2))
        self.assertEqual(cache.lookup(b"b"), "miss")
        self.assertTrue(cache.poll()[0].success)
        cache.submit_store(2, [b"b"], self.buffers(2))
        self.assertTrue(cache.poll(wait=True)[0].success)

    def test_oversized_batch_rejection_preserves_existing_data(self):
        self.store()
        with self.assertRaises(BlockingIOError):
            self.cache.submit_store(2, [b"d", b"e", b"f", b"g"], self.buffers(4, 5, 6, 7))
        self.assertEqual([self.cache.lookup(key) for key in (b"a", b"b", b"c")], ["hit"] * 3)

    def test_io_admission_failure_releases_reservations(self):
        with mock.patch.object(self.cache._io, "submit", side_effect=BlockingIOError("full")):
            with self.assertRaises(BlockingIOError):
                self.cache.submit_store(1, [b"a"], self.buffers(1))
        self.assertEqual(self.cache.stats()["blocks"], 0)
        self.store()

    def test_invalid_buffers_and_duplicate_ids(self):
        for keys, buffers in (([b"a", b"a"], self.buffers(1, 2)),
                              ([b"a"], [memoryview(bytes(4096))]),
                              ([b"a"], [memoryview(bytearray(3))])):
            with self.assertRaises(ValueError):
                self.cache.submit_store(1, keys, buffers)
        self.cache.submit_store(1, [b"a"], self.buffers(1))
        with self.assertRaises(ValueError):
            self.cache.submit_store(1, [b"b"], self.buffers(2))
        self.cache.poll(wait=True)

    def test_shutdown_drains_and_keeps_completion(self):
        self.cache.submit_store(1, [b"a"], self.buffers(1))
        self.cache.close()
        self.assertTrue(self.cache.poll()[0].success)
        with self.assertRaisesRegex(ValueError, "closed"):
            self.cache.lookup(b"a")

    def test_native_coalesces_and_scatter_restores(self):
        library = Path(__file__).resolve().parents[3] / "work/native/libliteinfer_store.so"
        if not library.exists():
            self.assertEqual(self.cache.stats()["backend"], "posix")
            return
        cache = self.make_cache(backend="native", library=library)
        cache.submit_store(1, [b"a", b"b", b"c"], self.buffers(1, 2, 3))
        self.assertTrue(cache.poll(wait=True)[0].success)
        output = self.buffers(0, 0, 0)
        cache.submit_load(2, [b"c", b"a", b"b"], output)
        self.assertTrue(cache.poll(wait=True)[0].success)
        self.assertEqual([view[0] for view in output], [3, 1, 2])
        self.assertEqual(cache.stats()["io_calls"], 2)


if __name__ == "__main__":
    unittest.main()
