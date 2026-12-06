"""Real asynchronous writable I/O, bounded queues and buffer cancellation."""
from concurrent.futures import CancelledError
import errno
import mmap
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from liteinfer_linux.async_io import AsyncPageIO
from liteinfer_linux.cache_config import CacheScope, TieredCacheConfig


class ConfigTests(unittest.TestCase):
    def test_scope_isolates_tenant_revision_adapter_rope_and_state(self):
        from dataclasses import replace
        scope = CacheScope("revision-a")
        for name in vars(scope):
            self.assertNotEqual(scope.fingerprint(), replace(scope, **{name: "different"}).fingerprint())
        for values in ({"gpu_bytes": -1}, {"page_tokens": 0}, {"io_depth": 0},
                       {"high_watermark": 0.5, "low_watermark": 0.6},
                       {"io_backend": "io_uring"}, {"io_backend": "native"}, {"heat_half_life": 0}):
            with self.assertRaises(ValueError):
                TieredCacheConfig(Path("unused"), **values)


@unittest.skipUnless(hasattr(os, "preadv"), "Linux positional vector I/O required")
class AsyncIOTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def open(self, **kwargs):
        queue = AsyncPageIO(Path(self.directory.name), 16 * 4096, 2, **kwargs)
        self.addCleanup(queue.close)
        return queue

    def buffers(self, count):
        raw = mmap.mmap(-1, 4096 * count)
        return raw, [memoryview(raw)[i * 4096:(i + 1) * 4096] for i in range(count)]

    def test_native_and_posix_roundtrip_direct_and_coalescing(self):
        library = Path(os.environ.get("LITEINFER_STORE_LIBRARY", "work/native/libliteinfer_store.so"))
        backends = ["posix"] + (["native"] if library.is_file() else [])
        for backend in backends:
            for direct in (False, True):
                queue = self.open(backend=backend, library=library if backend == "native" else None, direct=direct)
                raw, buffers = self.buffers(4)
                try:
                    for index, buffer in enumerate(buffers):
                        buffer[:] = bytes([index + 1]) * 4096
                    result = queue.poll(queue.submit([0, 4096, 8192, 12288], buffers, True), wait=True)
                    self.assertEqual(result.bytes, 16384)
                    self.assertEqual(result.calls, 1 if backend == "native" else 4)
                    for buffer in buffers:
                        buffer[:] = b"\x00" * 4096
                    queue.poll(queue.submit([12288, 8192, 4096, 0], buffers, False), wait=True)
                    for index, buffer in enumerate(buffers):
                        self.assertEqual(bytes(buffer), bytes([4 - index]) * 4096)
                finally:
                    for buffer in buffers:
                        buffer.release()
                    raw.close()

    def test_bounded_queue_cancel_running_and_queued_and_completion_consumption(self):
        queue = self.open(backend="posix")
        entered, proceed = threading.Event(), threading.Event()
        transfer = queue._transfer
        def delayed(*args):
            entered.set()
            if not proceed.wait(5):
                raise TimeoutError("Test did not release I/O")
            return transfer(*args)
        with mock.patch.object(queue, "_transfer", side_effect=delayed):
            one = queue.submit([0], [memoryview(bytearray(4096))], True)
            self.assertTrue(entered.wait(5))
            two = queue.submit([4096], [memoryview(bytearray(4096))], True)
            self.assertIsNone(queue.poll(one))
            self.assertFalse(queue.cancel(one))
            self.assertTrue(queue.cancel(two))
            with self.assertRaises(BlockingIOError):
                queue.submit([8192], [memoryview(bytearray(4096))], True)
            with self.assertRaises(CancelledError):
                queue.poll(two, wait=True)
            # A cancelled public future must not permit unbounded cancelled
            # work items to accumulate behind the blocked native operation.
            for _ in range(32):
                with self.assertRaises(BlockingIOError):
                    queue.submit([8192], [memoryview(bytearray(4096))], True)
            proceed.set()
            queue.poll(one, wait=True)
            with self.assertRaises(KeyError):
                queue.poll(one)

    def test_short_io_eintr_validation_and_explicit_backend_failures(self):
        queue = self.open(backend="posix")
        original = os.pwritev
        calls = 0
        def short(fd, views, offset):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise InterruptedError(errno.EINTR, "injected")
            return original(fd, [views[0][:1024]], offset)
        with mock.patch("os.pwritev", side_effect=short):
            result = queue.poll(queue.submit([0], [memoryview(bytearray(4096))], True), wait=True)
        self.assertEqual(result.calls, 4)
        with mock.patch("os.preadv", return_value=0):
            with self.assertRaises(OSError):
                queue.poll(queue.submit([0], [memoryview(bytearray(4096))], False), wait=True)
        for offsets, buffers in [([-1], [bytearray(4096)]), ([0], [bytes(4096)]),
                                 ([0, 0], [bytearray(4096)] * 2)]:
            with self.assertRaises(ValueError):
                queue.submit(offsets, list(map(memoryview, buffers)), False)
        with self.assertRaises(OSError):
            self.open(backend="native", library=Path("absent-library.so"))
        auto = self.open(library=Path("absent-library.so"))
        self.assertEqual(auto.backend, "posix")
        self.assertIn("native unavailable", auto.fallback_reason)
