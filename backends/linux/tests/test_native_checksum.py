"""IEEE CRC32 parity and ownership for the fused native I/O boundary."""
import ctypes as ct
import errno
import os
from pathlib import Path
import random
import tempfile
import unittest
import zlib

from liteinfer_linux.async_io import AsyncPageIO, _CheckedStats
from liteinfer_linux.prefix_ssd import PrefixSSD


class NativeChecksumTests(unittest.TestCase):
    def setUp(self):
        self.library = Path(os.environ.get("LITEINFER_STORE_LIBRARY",
                                          "work/native/libliteinfer_store.so"))
        if not self.library.is_file():
            self.skipTest("Build the native library before native checksum tests")
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def open(self, checksum_backend="native", checksum=True):
        queue = AsyncPageIO(Path(self.directory.name), 16 * 4096, 2, backend="native",
                            library=self.library, checksum=checksum,
                            checksum_backend=checksum_backend)
        self.addCleanup(queue.close)
        return queue

    def test_ieee_crc_parity_scattered_reads_and_both_backends(self):
        for implementation in ("native", "python", "auto"):
            queue = self.open(implementation)
            buffers = [memoryview(bytearray(random.Random(i).randbytes(4096))) for i in range(4)]
            expected = tuple(zlib.crc32(view) for view in buffers)
            stored = queue.poll(queue.submit([0, 4096, 12288, 16384], buffers, True), True)
            self.assertEqual(stored.checksums, expected)
            self.assertEqual(stored.calls, 2)
            self.assertGreater(stored.queue_ns, 0)
            self.assertGreater(stored.io_ns, 0)
            self.assertGreaterEqual(stored.checksum_ns, 0)
            for view in buffers:
                view[:] = bytes(4096)
            loaded = queue.poll(queue.submit([16384, 0, 12288, 4096], buffers, False), True)
            self.assertEqual(loaded.checksums, tuple(expected[i] for i in (3, 0, 2, 1)))
            self.assertEqual(loaded.checksums, tuple(zlib.crc32(view) for view in buffers))

    def test_native_corruption_is_invalidated_and_disabled_crc_is_explicit(self):
        cache = PrefixSSD(Path(self.directory.name), 8192, 4096, backend="native",
                          library=self.library, checksum_backend="native")
        self.addCleanup(cache.close)
        cache.submit_store(1, [b"a"], [memoryview(bytearray(4096))])
        self.assertTrue(cache.poll(True)[0].success)
        offset = cache._entries[b"a"].slot * 4096
        os.pwrite(cache._io._file.fileno(), b"broken", offset)
        cache.submit_load(2, [b"a"], [memoryview(bytearray(4096))])
        self.assertFalse(cache.poll(True)[0].success)
        self.assertEqual(cache.lookup(b"a"), "miss")
        self.assertEqual(cache.stats()["checksum_backend"], "native")
        queue = self.open(checksum=False)
        result = queue.poll(queue.submit([0], [memoryview(bytearray(4096))], True), True)
        self.assertEqual(result.checksums, ())
        self.assertEqual(queue.checksum_backend, "disabled")

    def test_native_eof_reports_failure_and_releases_buffer(self):
        queue = self.open()
        os.ftruncate(queue._file.fileno(), 0)
        data = bytearray(4096)
        future = queue.submit([0], [memoryview(data)], False)
        with self.assertRaises(OSError):
            queue.poll(future, True)
        data.extend(b"released")
        self.assertFalse(queue._pending)

    def test_c_boundary_rejects_invalid_arguments(self):
        queue = self.open()
        checksums, stats = (ct.c_uint32 * 1)(), _CheckedStats()
        code = queue._native.li_transfer_checked(-1, None, None, 0, 4096, 0,
                                                 checksums, ct.byref(stats))
        self.assertEqual(code, -1)
        self.assertEqual(ct.get_errno(), errno.EINVAL)

    def test_standard_ieee_vector(self):
        queue = self.open()
        data = (ct.c_ubyte * 9)(*b"123456789")
        pointers = (ct.c_void_p * 1)(ct.addressof(data))
        offsets, checksums, stats = (ct.c_uint64 * 1)(0), (ct.c_uint32 * 1)(), _CheckedStats()
        result = queue._native.li_transfer_checked(queue._file.fileno(), pointers,
                    offsets, 1, 9, 1, checksums, ct.byref(stats))
        self.assertEqual(result, 0)
        self.assertEqual(checksums[0], 0xCBF43926)

    def test_parallel_native_jobs_keep_separate_crc_and_buffer_leases(self):
        cache = PrefixSSD(Path(self.directory.name), 4 * 4096, 4096, depth=4,
                          backend="native", library=self.library, workers=4,
                          checksum_backend="native")
        self.addCleanup(cache.close)
        self.assertIn(cache.stats()["checksum_provider"], ("native", "zlib", "libdeflate"))
        for index in range(4):
            cache.submit_store(index, [bytes([index])],
                               [memoryview(bytearray([index + 1]) * 4096)])
        self.assertTrue(all(result.success for result in cache.poll(True)))
        outputs = [memoryview(bytearray(4096)) for _ in range(4)]
        for index, output in enumerate(outputs):
            cache.submit_load(index, [bytes([index])], [output])
        self.assertTrue(all(result.success for result in cache.poll(True)))
        self.assertEqual([bytes(view) for view in outputs],
                         [bytes([index + 1]) * 4096 for index in range(4)])

    def test_invalid_backend_fails_before_opening_file(self):
        with self.assertRaises(ValueError):
            self.open("invalid")
        with self.assertRaises(ValueError):
            AsyncPageIO(Path(self.directory.name), 4096, 1, backend="posix",
                        checksum=True, checksum_backend="native")


if __name__ == "__main__":
    unittest.main()
