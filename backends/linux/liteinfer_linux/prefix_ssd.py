"""Bounded, process-local SSD prefix cache with a resident hash index.

Keys must already include the engine model/layout namespace and prefix hash.
Slots remain pinned until I/O completes, including failed and unread jobs.
The temporary backing file deliberately makes no restart-durability claim.
"""
from collections import OrderedDict, deque
from collections.abc import Hashable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Literal

from .async_io import AsyncPageIO, IOResult


@dataclass
class _Entry:
    slot: int
    generation: int
    state: Literal["writing", "ready", "invalid"] = "writing"
    pins: int = 0
    checksum: int | None = None


@dataclass(frozen=True)
class PrefixCompletion:
    job_id: int
    success: bool
    transfer_bytes: int = 0
    elapsed_ns: int = 0
    error: str | None = None


@dataclass
class _Pending:
    entries: list[tuple[Hashable, _Entry]]
    transferred: list[tuple[Hashable, _Entry]]
    future: Future[IOResult]
    write: bool


class PrefixSSD:
    """Nonblocking submissions; poll releases both SSD and caller buffers.

    LRU eviction only touches unpinned READY entries. Queue/capacity pressure
    rejects admission explicitly, leaving the caller free to recompute KV.
    CRC32 detects accidental corruption; it is not a security hash.
    """
    def __init__(self, directory: Path, capacity_bytes: int, block_bytes: int,
                 depth: int = 8, direct: bool = False, backend: str = "auto",
                 library: Path | None = None, checksum: bool = True, workers: int = 1,
                 checksum_backend: str = "auto"):
        if any(type(value) is not int or value <= 0
               for value in (capacity_bytes, block_bytes, depth)):
            raise ValueError("Capacity, block size and queue depth must be positive integers")
        self.capacity = capacity_bytes // block_bytes
        if not self.capacity:
            raise ValueError("SSD budget cannot hold one block")
        self.block_bytes, self.depth = block_bytes, depth
        self._io = AsyncPageIO(directory, self.capacity * block_bytes, depth,
                               direct, backend, library, checksum, workers, checksum_backend)
        self._entries: OrderedDict[Hashable, _Entry] = OrderedDict()
        self._free = list(reversed(range(self.capacity)))
        self._generations = [0] * self.capacity
        self._jobs: dict[int, _Pending] = {}
        self._done: deque[PrefixCompletion] = deque()
        self._ids: set[int] = set()
        self._lock, self._closed = threading.RLock(), False
        self._stats = dict(queries=0, hits=0, retries=0, evictions=0, stores=0,
                           loads=0, failed_jobs=0, read_bytes=0, write_bytes=0,
                           io_calls=0, checksum_failures=0)
        for operation in ("read", "write"):
            for metric in ("jobs", "queue_ns", "io_ns", "checksum_ns", "bridge_ns", "service_ns"):
                self._stats[f"{operation}_{metric}"] = 0

    def lookup(self, key: Hashable) -> Literal["hit", "miss", "retry"]:
        with self._lock:
            self._require_open()
            self._stats["queries"] += 1
            entry = self._entries.get(key)
            if entry is None or entry.state == "invalid":
                return "miss"
            if entry.state == "writing":
                self._stats["retries"] += 1
                return "retry"
            self._stats["hits"] += 1
            self._entries.move_to_end(key)
            return "hit"

    def _require_open(self) -> None:
        if self._closed:
            raise ValueError("Prefix cache is closed")

    def _validate(self, job_id: int, keys: Sequence[Hashable],
                  buffers: Sequence[memoryview]) -> None:
        self._require_open()
        if type(job_id) is not int or job_id in self._ids:
            raise ValueError("Require a unique integer job ID until completion is polled")
        if not keys or len(keys) != len(buffers) or len(set(keys)) != len(keys):
            raise ValueError("Require distinct keys and one buffer per key")
        if any(view.readonly or not view.c_contiguous or view.nbytes != self.block_bytes
               for view in buffers):
            raise ValueError("Require writable contiguous buffers of exactly one block")
        if len(self._ids) >= self.depth:
            raise BlockingIOError("Prefix completion queue is full; poll first")

    def _remove(self, key: Hashable, entry: _Entry) -> None:
        if entry.pins or self._entries.get(key) is not entry:
            raise RuntimeError("Attempt to recycle a pinned or stale SSD slot")
        del self._entries[key]
        self._free.append(entry.slot)

    def _reserve(self, keys: Sequence[Hashable]) -> list[tuple[Hashable, _Entry]]:
        protected = set(keys)
        missing = [key for key in keys if key not in self._entries]
        if any(self._entries[key].state != "ready" for key in keys if key in self._entries):
            raise BlockingIOError("A requested prefix is still in flight or invalid")
        required = max(0, len(missing) - len(self._free))
        victims = []
        if required:
            for key, entry in self._entries.items():
                if not entry.pins and key not in protected:
                    victims.append((key, entry))
                    if len(victims) == required:
                        break
        if len(victims) < required:
            raise BlockingIOError("SSD capacity is pinned or batch exceeds capacity")
        for key, entry in victims:
            self._remove(key, entry)
            self._stats["evictions"] += 1
        for key in missing:
            slot = self._free.pop()
            self._generations[slot] += 1
            self._entries[key] = _Entry(slot, self._generations[slot])
        return [(key, self._entries[key]) for key in keys]

    def submit_store(self, job_id: int, keys: Sequence[Hashable],
                     buffers: Sequence[memoryview]) -> None:
        with self._lock:
            self._validate(job_id, keys, buffers)
            entries = self._reserve(keys)
            transfers = [(entry, view) for entry, view in zip(entries, buffers)
                         if entry[1].state == "writing"]
            self._submit(job_id, entries, transfers, True)

    def submit_load(self, job_id: int, keys: Sequence[Hashable],
                    buffers: Sequence[memoryview]) -> None:
        with self._lock:
            self._validate(job_id, keys, buffers)
            if any(key not in self._entries or self._entries[key].state != "ready" for key in keys):
                raise KeyError("Prefix was evicted, invalid or not yet written")
            entries = [(key, self._entries[key]) for key in keys]
            self._submit(job_id, entries, list(zip(entries, buffers)), False)

    def _submit(self, job_id: int, entries: list[tuple[Hashable, _Entry]],
                transfers: list[tuple[tuple[Hashable, _Entry], memoryview]], write: bool) -> None:
        for key, entry in entries:
            entry.pins += 1
            self._entries.move_to_end(key)
        transfers.sort(key=lambda pair: pair[0][1].slot)
        changed = [entry for entry, _ in transfers]
        try:
            future = self._io.submit([entry.slot * self.block_bytes for _, entry in changed],
                                     [view for _, view in transfers], write) if transfers else None
        except Exception:
            self._release(entries, changed if write else [])
            raise
        self._ids.add(job_id)
        if future is None:
            self._release(entries, [])
            self._done.append(PrefixCompletion(job_id, True))
        else:
            self._jobs[job_id] = _Pending(entries, changed, future, write)

    def _release(self, entries: list[tuple[Hashable, _Entry]],
                 invalid: list[tuple[Hashable, _Entry]]) -> None:
        for _, entry in invalid:
            entry.state = "invalid"
        for key, entry in entries:
            if self._entries.get(key) is not entry or self._generations[entry.slot] != entry.generation:
                raise RuntimeError("SSD slot generation changed before completion")
            entry.pins -= 1
            if entry.state == "invalid" and not entry.pins:
                self._remove(key, entry)

    def _finish(self, job_id: int, job: _Pending, wait: bool) -> PrefixCompletion | None:
        try:
            result = self._io.poll(job.future, wait)
        except Exception as error:
            self._stats["failed_jobs"] += 1
            self._release(job.entries, job.transferred)
            return PrefixCompletion(job_id, False, error=f"{type(error).__name__}: {error}")
        if result is None:
            return None
        self._stats["io_calls"] += result.calls
        operation = "write" if job.write else "read"
        self._stats[f"{operation}_jobs"] += 1
        self._stats[f"{operation}_service_ns"] += result.elapsed_ns
        for metric in ("queue_ns", "io_ns", "checksum_ns", "bridge_ns"):
            self._stats[f"{operation}_{metric}"] += getattr(result, metric)
        self._stats["write_bytes" if job.write else "read_bytes"] += result.bytes
        invalid = []
        for index, pair in enumerate(job.transferred):
            entry, checksum = pair[1], result.checksums[index] if result.checksums else None
            if job.write:
                entry.state, entry.checksum = "ready", checksum
            elif checksum != entry.checksum:
                invalid.append(pair)
        self._stats["checksum_failures"] += len(invalid)
        self._stats["failed_jobs"] += bool(invalid)
        self._stats["stores" if job.write else "loads"] += len(job.transferred)
        self._release(job.entries, invalid)
        return PrefixCompletion(job_id, not invalid, result.bytes, result.elapsed_ns,
                                "SSD checksum mismatch" if invalid else None)

    def poll(self, wait: bool = False) -> list[PrefixCompletion]:
        with self._lock:
            self._collect(wait)
            result = list(self._done)
            self._done.clear()
            for completion in result:
                self._ids.remove(completion.job_id)
            return result

    def _collect(self, wait: bool) -> None:
        for job_id, job in list(self._jobs.items()):
            completion = self._finish(job_id, job, wait)
            if completion is not None:
                del self._jobs[job_id]
                self._done.append(completion)

    def drain(self) -> None:
        """Wait without consuming completions, so callers can still release leases."""
        with self._lock:
            self._collect(True)

    def has_pending_work(self) -> bool:
        with self._lock:
            return bool(self._ids)

    def stats(self) -> dict[str, int | str | bool]:
        with self._lock:
            return {**self._stats, "blocks": len(self._entries), "capacity_blocks": self.capacity,
                    "pending_jobs": len(self._ids), "backend": self._io.backend,
                    "direct": self._io.direct, "checksum": self._io.checksum,
                    "checksum_backend": self._io.checksum_backend,
                    "checksum_provider": self._io.checksum_provider,
                    "workers": self._io.workers,
                    "capacity_bytes": self.capacity * self.block_bytes}

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self.drain()
            self._closed = True
            self._io.close()
