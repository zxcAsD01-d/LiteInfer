import concurrent.futures
import errno
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from liteinfer_linux.storage import NativeStore, library


LIBRARY = Path(os.environ.get("LITEINFER_STORE_LIBRARY", "work/native/libliteinfer_store.so"))


@unittest.skipUnless(LIBRARY.is_file(), "Build the optional Linux native store first")
class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "blocks.bin"
        self.keys = np.random.default_rng(9).permutation(96).astype(np.uint64)
        self.keys[:2] = [2**64 - 1, 1000]
        self.payload = np.empty((96, 8192), dtype=np.uint8)
        for index, row in enumerate(self.payload):
            row.fill(index)
            row[:8] = self.keys[index:index + 1].view(np.uint8)
        self.path.write_bytes(self.payload.tobytes())
        self.lib = library(LIBRARY)

    def open(self, capacity=16, direct=False, merge=True, uring=False):
        result = NativeStore(self.lib, self.path, self.keys, 8192, capacity, direct, merge, uring)
        self.addCleanup(result.close)
        return result

    def test_hash_matches_full_keys_and_physical_ordinals(self):
        store = self.open()
        np.testing.assert_array_equal(store.lookup(self.keys[::-1]), np.arange(96)[::-1])
        with self.assertRaises(FileNotFoundError):
            store.lookup(np.array([2**63], dtype=np.uint64))

    def test_evictions_zero_capacity_and_exact_budget(self):
        rng = np.random.default_rng(7)
        for capacity in (0, 1, 16, 96):
            store = self.open(capacity)
            target = np.empty((24, 8192), dtype=np.uint8)
            for _ in range(12):
                positions = rng.choice(96, 24, replace=False)
                store.fetch(self.keys[positions], target)
                np.testing.assert_array_equal(target, self.payload[positions])

    def test_warm_hits_and_coalescing_restore_request_order(self):
        order = np.random.default_rng(4).permutation(16)
        target = np.empty((16, 8192), dtype=np.uint8)
        store = self.open()
        first = store.fetch(self.keys[order], target)
        self.assertEqual(first["read_calls"], 1)
        np.testing.assert_array_equal(target, self.payload[order])
        self.assertEqual(store.fetch(self.keys[order], target)["hits"], 16)
        self.assertEqual(self.open(0, merge=False).fetch(self.keys[order], target)["read_calls"], 16)

    def test_rejects_bad_inputs_closed_store_and_truncated_file(self):
        store = self.open()
        target = np.empty((2, 8192), dtype=np.uint8)
        with self.assertRaises(ValueError):
            store.fetch(self.keys[:1].repeat(2), target)
        with self.assertRaises(ValueError):
            store.fetch(self.keys[:2], target[:, ::2])
        target.flags.writeable = False
        with self.assertRaises(ValueError):
            store.fetch(self.keys[:2], target)
        store.close()
        with self.assertRaises(ValueError):
            store.lookup(self.keys[:1])
        self.path.write_bytes(b"truncated")
        with self.assertRaises(OSError):
            self.open()

    def test_concurrent_sessions_keep_identity(self):
        store = self.open()
        def read(seed):
            positions = np.random.default_rng(seed).choice(96, 16, replace=False)
            target = np.empty((16, 8192), dtype=np.uint8)
            store.fetch(self.keys[positions], target)
            np.testing.assert_array_equal(target, self.payload[positions])
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            list(pool.map(read, range(32)))

    def test_direct_reads_and_alignment(self):
        try:
            store = self.open(direct=True)
        except OSError as error:
            if error.errno in (errno.EINVAL, errno.EOPNOTSUPP):
                self.skipTest(f"Filesystem does not support O_DIRECT: {error}")
            raise
        raw = np.empty(8192 * 16 + 4096, dtype=np.uint8)
        offset = (-raw.ctypes.data) % 4096
        target = raw[offset:offset + 8192 * 16].reshape(16, 8192)
        order = np.arange(15, -1, -1)
        store.fetch(self.keys[order], target)
        np.testing.assert_array_equal(target, self.payload[order])
        with self.assertRaises(OSError):
            store.fetch(self.keys[order], raw[offset + 1:offset + 1 + 8192 * 16])

    def test_uring_completion_errors_and_concurrent_identity(self):
        if not self.lib.li_uring_compiled() or self.lib.li_uring_probe():
            self.skipTest("io_uring unavailable in this build or sandbox")
        store = self.open(capacity=0, merge=False, uring=True)
        target = np.empty((96, 8192), dtype=np.uint8)
        order = np.random.default_rng(6).permutation(96)
        for _ in range(4):
            stats = store.fetch(self.keys[order], target)
            np.testing.assert_array_equal(target, self.payload[order])
            self.assertEqual(stats["submission_calls"], 3)
        self.path.write_bytes(b"")
        with self.assertRaises(OSError):
            store.fetch(self.keys[order], target)
        self.path.write_bytes(self.payload.tobytes())
        store.fetch(self.keys[order], target)
        np.testing.assert_array_equal(target, self.payload[order])
