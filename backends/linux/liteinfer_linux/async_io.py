"""Bounded background positional I/O; buffers stay leased until completion."""
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes as ct
from dataclasses import dataclass, replace
import errno
import fcntl
import os
from pathlib import Path
import tempfile
import threading
import time
import zlib


@dataclass(frozen=True)
class IOResult:
    calls: int
    bytes: int
    elapsed_ns: int
    checksums: tuple[int, ...] = ()
    queue_ns: int = 0
    io_ns: int = 0
    checksum_ns: int = 0
    bridge_ns: int = 0


class _NativeStats(ct.Structure):
    _fields_ = [("calls", ct.c_uint64), ("bytes", ct.c_uint64)]


class _CheckedStats(ct.Structure):
    _fields_ = [("calls", ct.c_uint64), ("bytes", ct.c_uint64),
                ("io_ns", ct.c_uint64), ("checksum_ns", ct.c_uint64)]


class AsyncPageIO:
    """Bounded positional I/O workers; executing buffers stay leased.

    The native backend coalesces adjacent file offsets with preadv/pwritev.
    This is background POSIX I/O, not an io_uring implementation.
    """
    def __init__(self, directory: Path, capacity_bytes: int, depth: int,
                 direct: bool = False, backend: str = "auto", library: Path | None = None,
                 checksum: bool = False, workers: int = 1,
                 checksum_backend: str = "auto"):
        if (capacity_bytes <= 0 or depth <= 0 or type(workers) is not int
                or workers < 1 or workers > depth):
            raise ValueError("Require a positive file capacity and queue depth")
        self._native, self.fallback_reason = self._load_backend(backend, library)
        if checksum_backend not in ("auto", "native", "python"):
            raise ValueError("Checksum backend must be auto, native or python")
        available = self._native is not None and hasattr(self._native, "li_transfer_checked")
        if checksum and checksum_backend == "native" and not available:
            raise ValueError("Native checksum requires a library with li_transfer_checked")
        provider = getattr(self._native, "li_checksum_provider", None) if available else None
        provider_name = provider().decode("ascii") if provider is not None else "native"
        # Fusion alone did not pass real-engine regression checks with zlib.
        # Keep that explicit ablation available, but only auto-enable fast CRC.
        use_native = available and (checksum_backend == "native" or
                                    checksum_backend == "auto" and provider_name == "libdeflate")
        self.checksum_backend = ("native" if use_native else "python") if checksum else "disabled"
        self.checksum_provider = provider_name if self.checksum_backend == "native" else \
            "python-zlib" if checksum else "disabled"
        self.backend = "native" if self._native is not None else "posix"
        if direct and not hasattr(os, "O_DIRECT"):
            raise OSError(errno.ENOTSUP, "O_DIRECT is unavailable on this platform")
        directory.mkdir(parents=True, exist_ok=True)
        self._file = tempfile.TemporaryFile(dir=directory)
        try:
            os.ftruncate(self._file.fileno(), capacity_bytes)
            if direct:
                flags = fcntl.fcntl(self._file.fileno(), fcntl.F_GETFL)
                fcntl.fcntl(self._file.fileno(), fcntl.F_SETFL, flags | os.O_DIRECT)
        except BaseException:
            self._file.close()
            raise
        self.capacity_bytes, self.depth, self.direct = capacity_bytes, depth, direct
        self.checksum = checksum
        self.workers = workers
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="liteinfer-kv-io")
        self._lock = threading.RLock()
        self._slots = threading.BoundedSemaphore(depth)
        self._pending: set[Future[IOResult]] = set()
        self._buffers: dict[Future[IOResult], list[memoryview]] = {}
        self._closed = False

    @staticmethod
    def _load_backend(backend: str, path: Path | None):
        if backend not in ("auto", "posix", "native"):
            raise ValueError("Unsupported online I/O backend")
        if backend == "posix":
            return None, "explicit POSIX backend"
        if path is None:
            if backend == "native":
                raise ValueError("Native I/O requires a library path")
            return None, "no native library configured"
        try:
            lib = ct.CDLL(str(path.resolve()), use_errno=True)
            lib.li_transfer.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p),
                                       ct.POINTER(ct.c_uint64), ct.c_size_t, ct.c_size_t,
                                       ct.c_int, ct.POINTER(_NativeStats)]
            lib.li_transfer.restype = ct.c_int
            checked = getattr(lib, "li_transfer_checked", None)
            if checked is not None:
                checked.argtypes = lib.li_transfer.argtypes[:-1] + [
                    ct.POINTER(ct.c_uint32), ct.POINTER(_CheckedStats)]
                checked.restype = ct.c_int
            provider = getattr(lib, "li_checksum_provider", None)
            if provider is not None:
                provider.argtypes, provider.restype = [], ct.c_char_p
            return lib, ""
        except (OSError, AttributeError) as error:
            if backend == "native":
                raise
            return None, f"native unavailable: {error}"

    def submit(self, offsets: list[int], buffers: list[memoryview], write: bool) -> Future[IOResult]:
        if not offsets or len(offsets) != len(buffers):
            raise ValueError("Require one buffer per offset")
        views = [memoryview(buffer).cast("B") for buffer in buffers]
        size = len(views[0])
        if (size <= 0 or any(len(view) != size or view.readonly for view in views)
                or any(type(offset) is not int or offset < 0 or offset % size
                       or offset + size > self.capacity_bytes for offset in offsets)
                or len(set(offsets)) != len(offsets)):
            raise ValueError("I/O needs writable equal-size buffers and distinct in-range offsets")
        with self._lock:
            if self._closed:
                raise ValueError("I/O queue is closed")
            if len(self._pending) >= self.depth or not self._slots.acquire(blocking=False):
                raise BlockingIOError(errno.EAGAIN, "KV I/O queue is full; poll a completion")
            future: Future[IOResult] = Future()
            self._pending.add(future)
            self._buffers[future] = views
            try:
                self._pool.submit(self._execute, future, offsets.copy(), views, write,
                                  time.perf_counter_ns())
            except BaseException:
                self._pending.remove(future)
                self._release_buffers(future)
                self._slots.release()
                raise
            return future

    def _execute(self, future: Future[IOResult], offsets: list[int],
                 buffers: list[memoryview], write: bool, submitted_ns: int) -> None:
        queued = time.perf_counter_ns() - submitted_ns
        if not future.set_running_or_notify_cancel():
            self._slots.release()
            return
        try:
            result = self._transfer(offsets, buffers, write)
        except BaseException as error:
            self._slots.release()
            future.set_exception(error)
        else:
            self._slots.release()
            future.set_result(replace(result, queue_ns=queued))

    def _release_buffers(self, future: Future[IOResult]) -> None:
        for view in self._buffers.pop(future, []):
            view.release()

    def _transfer(self, offsets: list[int], buffers: list[memoryview], write: bool) -> IOResult:
        begin = time.perf_counter_ns()
        if self._native is None:
            calls = sum(self._posix(offset, view, write) for offset, view in zip(offsets, buffers))
            return self._finish_python_crc(buffers, begin, calls)
        pointers = (ct.c_void_p * len(buffers))(*(ct.addressof(ct.c_char.from_buffer(v))
                                                  for v in buffers))
        positions = (ct.c_uint64 * len(offsets))(*offsets)
        if self.checksum_backend == "native":
            checksums, stats = (ct.c_uint32 * len(buffers))(), _CheckedStats()
            result = self._native.li_transfer_checked(self._file.fileno(), pointers, positions,
                len(buffers), len(buffers[0]), int(write), checksums, ct.byref(stats))
        else:
            stats = _NativeStats()
            result = self._native.li_transfer(self._file.fileno(), pointers, positions,
                len(buffers), len(buffers[0]), int(write), ct.byref(stats))
        if result:
            code = ct.get_errno()
            raise OSError(code, f"Native KV transfer: {os.strerror(code)}")
        if self.checksum_backend != "native":
            return self._finish_python_crc(buffers, begin, stats.calls)
        elapsed = time.perf_counter_ns() - begin
        return IOResult(stats.calls, stats.bytes, elapsed, tuple(checksums), io_ns=stats.io_ns,
                        checksum_ns=stats.checksum_ns,
                        bridge_ns=max(0, elapsed - stats.io_ns - stats.checksum_ns))

    def _finish_python_crc(self, buffers: list[memoryview], begin: int, calls: int) -> IOResult:
        transferred = time.perf_counter_ns()
        checksums = tuple(zlib.crc32(view) for view in buffers) if self.checksum else ()
        end = time.perf_counter_ns()
        return IOResult(calls, sum(map(len, buffers)), end - begin, checksums,
                        io_ns=transferred - begin, checksum_ns=end - transferred)

    def _posix(self, offset: int, view: memoryview, write: bool) -> int:
        done = calls = 0
        while done < len(view):
            try:
                count = (os.pwritev if write else os.preadv)(
                    self._file.fileno(), [view[done:]], offset + done)
            except InterruptedError:
                continue
            if count <= 0:
                raise OSError(errno.EIO, "Short KV page transfer")
            done, calls = done + count, calls + 1
        return calls

    def poll(self, future: Future[IOResult], wait: bool = False) -> IOResult | None:
        with self._lock:
            if future not in self._pending:
                raise KeyError("Unknown or already consumed I/O completion")
            if not wait and not future.done():
                return None
            try:
                return future.result()
            finally:
                self._pending.remove(future)
                self._release_buffers(future)

    def cancel(self, future: Future[IOResult]) -> bool:
        with self._lock:
            if future not in self._pending:
                raise KeyError("Unknown or already consumed I/O request")
            cancelled = future.cancel()
            if cancelled:
                for view in self._buffers.get(future, []):
                    view.release()
            return cancelled

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._pool.shutdown(wait=True, cancel_futures=False)
        with self._lock:
            errors = []
            for future in list(self._pending):
                try:
                    if not future.cancelled():
                        future.result()
                except Exception as error:
                    errors.append(error)
            self._pending.clear()
            for future in list(self._buffers):
                self._release_buffers(future)
            self._file.close()
        if errors:
            raise ExceptionGroup("KV I/O failed while closing", errors)
