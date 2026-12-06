"""Reference-count and contiguous-read tests, including direct I/O."""
import mmap
import os
from pathlib import Path
import tempfile
import unittest

from liteinfer_linux.shared_store import SharedPageStore


class SharedStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)

    def store(self, **kwargs):
        store = SharedPageStore(Path(self.temporary.name), 4096, 8, **kwargs)
        self.addCleanup(store.close)
        return store

    def test_reference_ownership_and_generation(self):
        store = self.store()
        ref = store.write(memoryview(b"a" * 4096))
        store.retain(ref)
        store.read_into(ref, memoryview(bytearray(4096)))
        self.assertEqual(store.heat(ref)["access_count"], 1)
        self.assertGreater(store.heat(ref)["last_access_monotonic_ns"], 0)
        store.release(ref)
        self.assertEqual(store.stats()["active_pages"], 1)
        store.release(ref)
        with self.assertRaises(KeyError):
            store.retain(ref)
        with self.assertRaises(KeyError):
            store.release(ref)
        new = store.write(memoryview(b"b" * 4096))
        self.assertNotEqual(new.generation, ref.generation)

    def test_ten_thousand_reuses_keep_page_and_heat_metadata_bounded(self):
        store = self.store()
        payload, target = memoryview(b"r" * 4096), memoryview(bytearray(4096))
        for index in range(10000):
            ref = store.write(payload)
            if index % 16 == 0:
                store.read_into(ref, target)
                self.assertEqual(target, payload)
            store.release(ref)
        self.assertEqual(store.stats()["allocated_slots"], 1)
        self.assertEqual(store.stats()["active_pages"], 0)
        self.assertEqual(len(store._references), 0)
        self.assertEqual(len(store._accesses), 0)
        with self.assertRaises(KeyError):
            store.heat(ref)

    def test_coalesced_direct_reads_reduce_syscalls_without_reordering(self):
        store = self.store(direct=True)
        with mmap.mmap(-1, 4 * 4096) as raw:
            view = memoryview(raw)
            try:
                refs = []
                for index in range(4):
                    view[:4096] = bytes([index]) * 4096
                    refs.append(store.write(view[:4096]))
                store.read_many_into(refs, view)
                self.assertEqual(store.stats()["read_calls"], 1)
                self.assertEqual(store.stats()["coalesced_read_pages"], 4)
                self.assertEqual(store.heat(refs[0])["access_count"], 1)
                store.read_many_into([refs[3], refs[0]], view[:8192])
                self.assertEqual(view[:4096], bytes([3]) * 4096)
                self.assertEqual(view[4096:8192], bytes([0]) * 4096)
                self.assertEqual(store.stats()["read_calls"], 3)
            finally:
                view.release()

    def test_resident_hits_gaps_and_corruption_are_not_hidden(self):
        store = self.store(cpu_bytes=4096)
        refs = [store.write(memoryview(bytes([i]) * 4096)) for i in range(4)]
        target = memoryview(bytearray(4 * 4096))
        store.read_many_into(refs, target)
        self.assertEqual(store.stats()["hits"], 1)
        self.assertEqual(store.stats()["read_calls"], 1)
        for index in range(4):
            self.assertEqual(target[index * 4096:(index + 1) * 4096], bytes([index]) * 4096)
        os.pwrite(store._file.fileno(), b"corrupt", 0)
        with self.assertRaisesRegex(OSError, "checksum"):
            store.read_many_into([refs[0]], target[:4096])
        with self.assertRaises(ValueError):
            store.read_many_into(refs, target[:4096])
        with self.assertRaises(ValueError):
            store.read_many_into([refs[0]], memoryview(b"a" * 4096))
        store.release(refs[0])
        with self.assertRaises(KeyError):
            store.read_many_into([refs[0]], target[:4096])
