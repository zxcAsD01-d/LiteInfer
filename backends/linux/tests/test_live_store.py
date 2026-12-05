"""Live swap allocation, isolation, bounded residency and I/O fault checks."""
from concurrent.futures import ThreadPoolExecutor
import errno
import mmap
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from liteinfer_linux.live_store import LivePageStore


class LiveStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def store(self, capacity=8, cpu_bytes=0):
        store = LivePageStore(self.directory, 4096, capacity, cpu_bytes)
        self.addCleanup(store.close)
        return store

    def test_exact_pages_and_resident_budget(self):
        for budget in (0, 4095, 4096, 8192):
            store = self.store(cpu_bytes=budget)
            pages = [store.write(memoryview(bytes([i]) * 4096)) for i in range(8)]
            for i, page in enumerate(pages):
                out = bytearray(4096)
                store.read_into(page, memoryview(out))
                self.assertEqual(out, bytes([i]) * 4096)
                self.assertLessEqual(store.stats()["cpu_resident_bytes"], budget)
            store.sync()

    def test_lru_hits_evictions_and_full_budget(self):
        store = self.store(capacity=2, cpu_bytes=4096)
        first = store.write(memoryview(b"a" * 4096))
        second = store.write(memoryview(b"b" * 4096))
        target = memoryview(bytearray(4096))
        store.read_into(second, target)
        self.assertEqual(store.stats()["hits"], 1)
        store.read_into(first, target)
        self.assertEqual(store.stats()["read_calls"], 1)
        with self.assertRaises(MemoryError):
            store.write(memoryview(b"c" * 4096))
        self.assertEqual(store.stats()["active_pages"], 2)

    def test_reuse_rejects_stale_and_foreign_references(self):
        store, other = self.store(capacity=1), self.store(capacity=1)
        old = store.write(memoryview(b"a" * 4096))
        foreign = other.write(memoryview(b"z" * 4096))
        store.release(old)
        new = store.write(memoryview(b"b" * 4096))
        self.assertEqual(old.slot, new.slot)
        self.assertNotEqual(old.generation, new.generation)
        for ref in (old, foreign):
            with self.assertRaises(KeyError):
                store.read_into(ref, memoryview(bytearray(4096)))
            with self.assertRaises(KeyError):
                store.release(ref)
        self.assertEqual(store.stats()["allocated_slots"], 1)

    def test_write_error_rolls_back_slot_reservation(self):
        store = self.store(capacity=1)
        with mock.patch("liteinfer_linux.live_store.os.pwrite", side_effect=OSError(errno.ENOSPC, "full")):
            with self.assertRaises(OSError):
                store.write(memoryview(b"a" * 4096))
        self.assertEqual(store.stats()["active_pages"], 0)
        page = store.write(memoryview(b"b" * 4096))
        store.read_into(page, memoryview(bytearray(4096)))

    def test_partial_io_is_completed(self):
        store = self.store()
        write, read = os.pwrite, os.preadv
        def partial_write(fd, data, offset):
            return write(fd, data[:127], offset)
        def partial_read(fd, buffers, offset):
            return read(fd, [buffers[0][:251]], offset)
        with mock.patch("liteinfer_linux.live_store.os.pwrite", side_effect=partial_write):
            page = store.write(memoryview(b"x" * 4096))
        out = bytearray(4096)
        with mock.patch("liteinfer_linux.live_store.os.preadv", side_effect=partial_read):
            store.read_into(page, memoryview(out))
        self.assertEqual(out, b"x" * 4096)
        self.assertGreater(store.stats()["write_calls"], 1)
        self.assertGreater(store.stats()["read_calls"], 1)

    def test_zero_io_corruption_and_truncation_fail_explicitly(self):
        store = self.store()
        with mock.patch("liteinfer_linux.live_store.os.pwrite", return_value=0):
            with self.assertRaises(OSError):
                store.write(memoryview(b"a" * 4096))
        page = store.write(memoryview(b"b" * 4096))
        os.pwrite(store._file.fileno(), b"c", 0)
        with self.assertRaisesRegex(OSError, "checksum"):
            store.read_into(page, memoryview(bytearray(4096)))
        os.ftruncate(store._file.fileno(), 0)
        with self.assertRaisesRegex(OSError, "Short"):
            store.read_into(page, memoryview(bytearray(4096)))

    def test_bad_buffers_and_closed_store(self):
        store = self.store()
        for data in (memoryview(b"short"), memoryview(bytearray(8192))[::2]):
            with self.assertRaises(ValueError):
                store.write(data)
        page = store.write(memoryview(b"a" * 4096))
        with self.assertRaises(ValueError):
            store.read_into(page, memoryview(b"x" * 4096))
        store.close()
        store.close()
        with self.assertRaises(ValueError):
            store.stats()
        with self.assertRaises(ValueError):
            store.read_into(page, memoryview(bytearray(4096)))

    def test_concurrent_sessions_and_repeated_slot_reclamation(self):
        store = self.store(capacity=4, cpu_bytes=8192)
        def session(index):
            for _ in range(30):
                expected = bytes([index]) * 4096
                ref = store.write(memoryview(expected))
                output = bytearray(4096)
                store.read_into(ref, memoryview(output))
                self.assertEqual(output, expected)
                store.release(ref)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(session, range(4)))
        self.assertEqual(store.stats()["active_pages"], 0)
        self.assertLessEqual(store.stats()["allocated_slots"], 4)

    def test_direct_io_uses_aligned_buffers_without_fallback(self):
        with LivePageStore(self.directory, 4096, 1, direct=True) as store:
            with mmap.mmap(-1, 8192) as aligned:
                view = memoryview(aligned)
                try:
                    view[:4096] = b"d" * 4096
                    page = store.write(view[:4096])
                    store.read_into(page, view[4096:])
                    self.assertEqual(view[4096:], b"d" * 4096)
                    with self.assertRaises(OSError):
                        store.read_into(page, view[1:4097])
                    self.assertEqual(store.stats()["direct_io"], 1)
                finally:
                    view.release()
