"""Bounded, ephemeral KV swap pages with generation-safe slot reuse."""
from collections import OrderedDict
from dataclasses import dataclass
import errno
import fcntl
import hashlib
import os
from pathlib import Path
import secrets
import tempfile
import threading


@dataclass(frozen=True)
class PageRef:
    owner: int
    slot: int
    generation: int


class LivePageStore:
    """One process owns the swap file; metadata is not crash-persistent."""
    def __init__(self, directory: Path, page_bytes: int, capacity: int, cpu_bytes: int = 0,
                 direct: bool = False):
        if page_bytes <= 0 or capacity <= 0 or cpu_bytes < 0:
            raise ValueError("Require positive page size/capacity and nonnegative CPU budget")
        directory.mkdir(parents=True, exist_ok=True)
        self.page_bytes, self.capacity, self.cpu_bytes = page_bytes, capacity, cpu_bytes
        self._file = tempfile.TemporaryFile(dir=directory)
        try:
            os.ftruncate(self._file.fileno(), page_bytes * capacity)
            if direct:
                flags = fcntl.fcntl(self._file.fileno(), fcntl.F_GETFL)
                fcntl.fcntl(self._file.fileno(), fcntl.F_SETFL, flags | os.O_DIRECT)
        except BaseException:
            self._file.close()
            raise
        self._lock = threading.RLock()
        self._identity = secrets.randbits(128)
        self.direct = direct
        self._generations: list[int] = []
        self._free: list[int] = []
        self._active: dict[PageRef, bytes] = {}
        self._resident: OrderedDict[PageRef, bytes] = OrderedDict()
        self._counts = dict(reads=0, hits=0, read_bytes=0, written_bytes=0,
                            read_calls=0, write_calls=0, peak_pages=0, peak_cpu_bytes=0)

    def _check_open(self) -> None:
        if self._file.closed:
            raise ValueError("KV swap store is closed")

    def _check_ref(self, ref: PageRef) -> None:
        self._check_open()
        if ref not in self._active:
            raise KeyError("Released, stale or foreign KV page reference")

    def _view(self, data: memoryview, writable: bool = False) -> memoryview:
        view = memoryview(data)
        if not view.c_contiguous or (writable and view.readonly):
            raise ValueError("Expected a contiguous, writable destination or contiguous source")
        view = view.cast("B")
        if len(view) != self.page_bytes:
            raise ValueError("Page buffer must match the exact page size")
        return view

    def _cache(self, ref: PageRef, data: memoryview) -> None:
        if self.cpu_bytes < self.page_bytes:
            return
        self._resident[ref] = bytes(data)
        self._resident.move_to_end(ref)
        while len(self._resident) * self.page_bytes > self.cpu_bytes:
            self._resident.popitem(last=False)
        self._counts["peak_cpu_bytes"] = max(self._counts["peak_cpu_bytes"],
                                               len(self._resident) * self.page_bytes)

    def write(self, data: memoryview) -> PageRef:
        view = self._view(data)
        with self._lock:
            self._check_open()
            if not self._free and len(self._generations) == self.capacity:
                raise MemoryError("KV swap page budget exhausted")
            if not self._free:
                self._free.append(len(self._generations))
                self._generations.append(0)
            slot = self._free.pop()
            self._generations[slot] += 1
            ref = PageRef(self._identity, slot, self._generations[slot])
            try:
                self._write_all(slot * self.page_bytes, view)
            except BaseException:
                self._free.append(slot)
                raise
            self._active[ref] = hashlib.sha256(view).digest()
            self._cache(ref, view)
            self._counts["written_bytes"] += self.page_bytes
            self._counts["peak_pages"] = max(self._counts["peak_pages"], len(self._active))
            return ref

    def _write_all(self, offset: int, view: memoryview) -> None:
        done = 0
        while done < len(view):
            count = os.pwrite(self._file.fileno(), view[done:], offset + done)
            if count <= 0:
                raise OSError(errno.EIO, "Short KV swap write")
            done += count
            self._counts["write_calls"] += 1

    def read_into(self, ref: PageRef, target: memoryview) -> None:
        view = self._view(target, writable=True)
        with self._lock:
            self._check_ref(ref)
            self._counts["reads"] += 1
            if ref in self._resident:
                view[:] = self._resident[ref]
                self._resident.move_to_end(ref)
                self._counts["hits"] += 1
                return
            self._read_all(ref.slot * self.page_bytes, view)
            if hashlib.sha256(view).digest() != self._active[ref]:
                raise OSError(errno.EIO, "KV swap checksum mismatch")
            self._counts["read_bytes"] += self.page_bytes
            self._cache(ref, view)

    def _read_all(self, offset: int, view: memoryview) -> None:
        done = 0
        while done < len(view):
            count = os.preadv(self._file.fileno(), [view[done:]], offset + done)
            if count <= 0:
                raise OSError(errno.EIO, "Short KV swap read")
            done += count
            self._counts["read_calls"] += 1

    def release(self, ref: PageRef) -> None:
        with self._lock:
            self._check_ref(ref)
            del self._active[ref]
            self._resident.pop(ref, None)
            self._free.append(ref.slot)

    def stats(self) -> dict[str, int]:
        with self._lock:
            self._check_open()
            return {**self._counts, "active_pages": len(self._active),
                    "direct_io": int(self.direct),
                    "allocated_slots": len(self._generations), "free_slots": len(self._free),
                    "cpu_resident_bytes": len(self._resident) * self.page_bytes,
                    "disk_capacity_bytes": self.capacity * self.page_bytes}

    def sync(self) -> None:
        with self._lock:
            self._check_open()
            os.fdatasync(self._file.fileno())

    def close(self) -> None:
        with self._lock:
            self._file.close()
            self._active.clear()
            self._resident.clear()
            self._free.clear()

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
