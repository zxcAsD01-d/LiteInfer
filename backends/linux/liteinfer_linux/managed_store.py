"""Online immutable pages: GPU hot set, CPU warm set, deferred SSD backing."""
from concurrent.futures import Future
from dataclasses import dataclass, replace
from enum import StrEnum
import errno
import hashlib
import heapq
import math
import secrets
import sys
import threading
import time
from typing import Protocol
import weakref

import torch

from .async_io import AsyncPageIO, IOResult
from .cache_config import BlockIdentity, TieredCacheConfig
from .live_store import PageRef


class PageState(StrEnum):
    GPU_READY = "gpu_ready"
    CPU_READY = "cpu_ready"
    WRITE_PENDING = "write_pending"
    SSD_READY = "ssd_ready"
    READ_PENDING = "read_pending"
    IO_READY = "io_ready"
    RETIRED = "retired"


@dataclass
class _Page:
    identity: BlockIdentity
    references: int = 1
    gpu: int | None = None
    cpu: int | None = None
    disk: tuple[int, int] | None = None
    io: int | None = None
    checksum: bytes | None = None
    pending: Future[IOResult] | None = None
    gpu_event: torch.cuda.Event | None = None
    gpu_stream: int | None = None
    host_event: torch.cuda.Event | None = None
    reads: int = 0
    touched: int = 0
    last_access_ns: int = 0
    heat: float = 0.0
    rank_version: int = 0


@dataclass
class _Task:
    future: Future[IOResult]
    refs: tuple[PageRef, ...]
    write: bool


class _CacheClient(Protocol):
    @property
    def at_forward_boundary(self) -> bool: ...


class _HostPool:
    def __init__(self, budget: int, page_bytes: int, pinned: bool):
        self.capacity = max(0, (budget - 4095) // page_bytes)
        size = self.capacity * page_bytes + 4095 if self.capacity else 0
        self.raw = torch.empty(size, dtype=torch.uint8, pin_memory=pinned)
        offset = (-self.raw.data_ptr()) % 4096 if size else 0
        self.pages = self.raw[offset:offset + self.capacity * page_bytes].view(-1, page_bytes)
        self.free = list(reversed(range(self.capacity)))

    def view(self, slot: int) -> memoryview:
        return memoryview(self.pages[slot].numpy())


class ManagedPageStore:
    """A family shares one store; metadata mutation is serialized by its lock.

    Payload pools have hard byte limits. Python index cardinality is bounded;
    its shallow allocation is reported separately, not called a hard RSS cap.
    """
    def __init__(self, config: TieredCacheConfig, page_bytes: int, device: torch.device):
        if page_bytes <= 0 or page_bytes % 4096:
            raise ValueError("Managed pages must be positive and 4096-byte aligned")
        self.config, self.page_bytes, self.device = config, page_bytes, torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Online tiered pages currently support CPU and CUDA")
        self.lock = threading.RLock()
        self._owner = secrets.randbits(128)
        self._pages: dict[PageRef, _Page] = {}
        self._index: dict[BlockIdentity, PageRef] = {}
        self._generations: list[int] = []
        self._free_refs: list[int] = []
        self._disk_generations: list[int] = []
        self._disk_free: list[int] = []
        self._tasks: list[_Task] = []
        self._gpu_refs: set[PageRef] = set()
        self._gpu_heap: list[tuple[float, int, int, int, PageRef]] = []
        self._clients: weakref.WeakSet[_CacheClient] = weakref.WeakSet()
        self.gpu_generation = 0
        self.closed = self.failed = False
        self.sessions = self._clock = self._workspace = self._checkpoint = 0
        self._counts = dict(reads=0, gpu_hits=0, cpu_hits=0, ssd_reads=0, prefetched_pages=0,
                            read_calls=0, write_calls=0, read_bytes=0, written_bytes=0,
                            io_ns=0, io_wait_ns=0, checksum_ns=0, gpu_demotions=0,
                            cpu_demotions=0, gpu_promotions=0, cpu_promotions=0, admission_rejections=0,
                            peak_pages=0, peak_pending=0,
                            peak_workspace_bytes=0, peak_checkpoint_bytes=0,
                            gpu_resizes=0, gpu_resize_ns=0, gpu_resize_demoted_pages=0,
                            disk_copy_reclaims=0, cpu_eviction_budget_clamps=0)
        self._initialize_pools()

    def _initialize_pools(self) -> None:
        cuda = self.device.type == "cuda"
        capacity = self.config.gpu_bytes // self.page_bytes if cuda else 0
        self.gpu = torch.empty((capacity, self.page_bytes), dtype=torch.uint8, device=self.device)
        self._gpu_free = list(reversed(range(capacity)))
        self.cpu = _HostPool(self.config.cpu_bytes, self.page_bytes, cuda)
        self.io_pool = _HostPool(self.config.io_bytes, self.page_bytes, cuda)
        if self.cpu.capacity < 1 or self.io_pool.capacity < 1 or self.config.disk_bytes < self.page_bytes:
            raise ValueError("CPU and I/O budgets each need one aligned page; SSD needs one page")
        self._stream = torch.cuda.Stream(device=self.device) if cuda else None
        self._io = AsyncPageIO(self.config.directory, self.config.disk_bytes, self.config.io_depth,
                               self.config.direct, self.config.io_backend, self.config.native_library)

    def _check(self, ref: PageRef | None = None) -> None:
        if self.closed or self.failed:
            raise RuntimeError("Page store is closed or failed; close the family and create a new one")
        if ref is not None and (ref not in self._pages or self._pages[ref].references <= 0):
            raise KeyError("Released, stale or foreign page reference")

    def open_session(self) -> None:
        with self.lock:
            self._check()
            if self.sessions == self.config.max_branches:
                raise MemoryError("KV family branch budget exhausted")
            self.sessions += 1

    def close_session(self) -> None:
        with self.lock:
            self.sessions -= 1
            if self.sessions < 0:
                raise RuntimeError("Unbalanced KV session release")
            if not self.sessions:
                self.close()

    def register_client(self, client: _CacheClient) -> None:
        with self.lock:
            self._check()
            self._clients.add(client)

    def unregister_client(self, client: _CacheClient) -> None:
        with self.lock:
            self._clients.discard(client)

    def resize_gpu_budget(self, budget: int) -> dict[str, int]:
        """Replace the physical pool at a family-wide forward boundary.

        The budget covers this page pool only. Model, scratch and driver memory
        must be included separately when enforcing an engine-wide target.
        """
        if type(budget) is not int or budget < 0 or self.device.type != "cuda":
            raise ValueError("GPU resize requires CUDA and a nonnegative integer byte budget")
        with self.lock:
            self._check()
            if self.sessions != len(self._clients) or any(
                    not client.at_forward_boundary for client in self._clients):
                raise RuntimeError("GPU resize requires every live session at a complete forward boundary")
            old_bytes = self.gpu.numel()
            capacity = budget // self.page_bytes
            started = time.perf_counter_ns()
            demoted = len(self._gpu_refs) if capacity != len(self.gpu) else 0
            if capacity != len(self.gpu):
                self._replace_gpu_pool(capacity)
                self._counts["gpu_resizes"] += 1
                self._counts["gpu_resize_demoted_pages"] += demoted
            self.config = replace(self.config, gpu_bytes=budget)
            elapsed = time.perf_counter_ns() - started
            self._counts["gpu_resize_ns"] += elapsed
            return {"old_pool_bytes": old_bytes, "new_pool_bytes": self.gpu.numel(),
                    "requested_bytes": budget, "demoted_pages": demoted, "elapsed_ns": elapsed,
                    "generation": self.gpu_generation}

    def _replace_gpu_pool(self, capacity: int) -> None:
        try:
            self.drain()
            torch.cuda.synchronize(self.device)
            for ref in list(self._gpu_refs):
                self._demote_gpu(ref, self._pages[ref])
            self.drain()
            self._gpu_heap.clear()
            self._gpu_free.clear()
            self.gpu = torch.empty((0, self.page_bytes), dtype=torch.uint8, device=self.device)
            # Release the old allocation before asking CUDA for the new one.
            # This also releases unused allocator blocks, not live workspaces.
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
            self.gpu = torch.empty((capacity, self.page_bytes), dtype=torch.uint8, device=self.device)
            self._gpu_free = list(reversed(range(capacity)))
            self.gpu_generation += 1
        except Exception:
            self.failed = True
            raise

    def reserve(self, size: int, checkpoint: bool = False) -> None:
        with self.lock:
            self._check()
            used = self._checkpoint if checkpoint else self._workspace
            budget = self.config.checkpoint_bytes if checkpoint else self.config.workspace_bytes
            if size < 0 or used + size > budget:
                raise MemoryError("KV checkpoint/workspace byte budget exhausted")
            name = "_checkpoint" if checkpoint else "_workspace"
            setattr(self, name, used + size)
            peak = "peak_checkpoint_bytes" if checkpoint else "peak_workspace_bytes"
            self._counts[peak] = max(self._counts[peak], used + size)

    def unreserve(self, size: int, checkpoint: bool = False) -> None:
        with self.lock:
            name = "_checkpoint" if checkpoint else "_workspace"
            if size < 0 or size > getattr(self, name):
                raise RuntimeError("Unbalanced KV memory reservation")
            setattr(self, name, getattr(self, name) - size)

    def _new_ref(self) -> PageRef:
        if not self._free_refs:
            if len(self._generations) == self.config.max_pages:
                raise MemoryError("KV logical page/index budget exhausted")
            self._free_refs.append(len(self._generations))
            self._generations.append(0)
        slot = self._free_refs.pop()
        self._generations[slot] += 1
        return PageRef(self._owner, slot, self._generations[slot])

    def _disk_reclaimable(self, protected: set[PageRef]):
        return [(ref, page) for ref, page in self._pages.items()
                if ref not in protected and page.disk is not None and page.pending is None
                and (page.cpu is not None or page.gpu is not None) and page.references > 0]

    def _recycle_disk_copies(self, protected: set[PageRef]) -> None:
        # Prefer backing copies of hot resident pages; never discard the sole
        # durable copy or a slot still touched by an in-flight transfer.
        choices = heapq.nlargest(32, self._disk_reclaimable(protected),
                                key=lambda item: self._score(item[1]))
        for _, page in choices:
            self._disk_free.append(page.disk[0])
            page.disk, page.checksum = None, None
        self._counts["disk_copy_reclaims"] += len(choices)

    def _disk_slot(self, protected: set[PageRef]) -> tuple[int, int]:
        if not self._disk_free:
            if len(self._disk_generations) == self.config.disk_bytes // self.page_bytes:
                self._recycle_disk_copies(protected)
                if not self._disk_free:
                    raise MemoryError("KV SSD backing budget exhausted; no resident duplicate to reclaim")
            else:
                self._disk_free.append(len(self._disk_generations))
                self._disk_generations.append(0)
        slot = self._disk_free.pop()
        self._disk_generations[slot] += 1
        return slot, self._disk_generations[slot]

    def _touch(self, ref: PageRef, page: _Page) -> None:
        self._clock += 1
        age = self._clock - page.touched
        page.heat = page.heat * math.exp2(-age / self.config.heat_half_life) + 1
        page.touched, page.reads = self._clock, page.reads + 1
        page.last_access_ns = time.monotonic_ns()

    def _gpu_key(self, page: _Page) -> float:
        if self.config.policy == "lru":
            return float(page.touched)
        # Common clock decay cancels when comparing pages. Log space avoids
        # overflow and makes immutable heap priorities valid as time advances.
        return (math.log2(page.heat) + page.touched / self.config.heat_half_life
                + math.log2(1 + math.log2(page.references)))

    def _rank_gpu(self, ref: PageRef, page: _Page) -> None:
        if page.gpu is None or page.references <= 0:
            return
        page.rank_version += 1
        item = (self._gpu_key(page), page.touched, ref.slot, page.rank_version, ref)
        heapq.heappush(self._gpu_heap, item)
        if len(self._gpu_heap) > 4 * max(1, len(self._gpu_refs)):
            self._gpu_heap = [(self._gpu_key(p), p.touched, r.slot, p.rank_version, r)
                              for r in self._gpu_refs if (p := self._pages[r]).references > 0]
            heapq.heapify(self._gpu_heap)

    def _gpu_victim(self, protected: set[PageRef]) -> tuple[PageRef, _Page]:
        held, selected = [], None
        while self._gpu_heap:
            item = heapq.heappop(self._gpu_heap)
            ref = item[-1]
            page = self._pages.get(ref)
            if page is None or page.gpu is None or page.references <= 0 or page.rank_version != item[-2]:
                continue
            # Reads only increase the priority, so an old entry is a lower
            # bound. Refresh it at eviction instead of pushing on every read.
            if page.touched != item[1]:
                self._rank_gpu(ref, page)
                continue
            held.append(item)
            if ref not in protected and page.pending is None:
                selected = (ref, page)
                break
        for item in held:
            heapq.heappush(self._gpu_heap, item)
        if selected is None:
            raise MemoryError("No reclaimable GPU page")
        return selected

    def _score(self, page: _Page) -> tuple[float, int]:
        reuse = page.heat * math.exp2(-(self._clock - page.touched) / 256)
        value = reuse * (1 + math.log2(page.references)) if self.config.policy == "reuse" else 0
        return value, page.touched

    def _victim(self, tier: str) -> tuple[PageRef, _Page]:
        if tier == "gpu":
            try:
                return self._gpu_victim(set())
            except MemoryError:
                self.poll(wait=True)
                return self._gpu_victim(set())
        choices = [(ref, page) for ref, page in self._pages.items()
                   if getattr(page, tier) is not None and page.pending is None and page.references > 0]
        if not choices:
            self.poll(wait=True)
            choices = [(ref, page) for ref, page in self._pages.items()
                       if getattr(page, tier) is not None and page.pending is None and page.references > 0]
        if not choices:
            raise MemoryError(f"No reclaimable {tier} page")
        return min(choices, key=lambda item: (*self._score(item[1]), item[0].slot))

    def put(self, identity: BlockIdentity, source: torch.Tensor) -> PageRef:
        if source.dtype != torch.uint8 or source.numel() != self.page_bytes or not source.is_contiguous():
            raise ValueError("Expected one packed, contiguous uint8 page")
        with self.lock:
            self._check()
            self.poll()
            if identity in self._index:
                raise ValueError("Logical page identity already exists; use retain for immutable sharing")
            ref = self._new_ref()
            page = _Page(identity)
            try:
                self._place(page, source)
            except BaseException:
                self._free_refs.append(ref.slot)
                raise
            self._pages[ref], self._index[identity] = page, ref
            if page.gpu is not None:
                self._gpu_refs.add(ref)
            self._touch(ref, page)
            self._rank_gpu(ref, page)
            self._counts["peak_pages"] = max(self._counts["peak_pages"], len(self._pages))
            return ref

    def _place(self, page: _Page, source: torch.Tensor) -> None:
        capacity = len(self.gpu)
        high = max(1, int(capacity * self.config.high_watermark))
        if capacity and capacity - len(self._gpu_free) >= high:
            target = int(capacity * self.config.low_watermark)
            while capacity - len(self._gpu_free) > target:
                self._demote_gpu(*self._victim("gpu"))
        if capacity:
            slot = self._gpu_free[-1]
            self.gpu[slot].copy_(source, non_blocking=True)
            page.gpu_event = torch.cuda.Event()
            stream = torch.cuda.current_stream(self.device)
            page.gpu_event.record(stream)
            page.gpu_stream = stream.cuda_stream
            page.gpu = self._gpu_free.pop()
        else:
            slot = self._cpu_slot()
            try:
                self.cpu.pages[slot].copy_(source)
            except BaseException:
                self.cpu.free.append(slot)
                raise
            page.cpu = slot

    def _demote_gpu(self, ref: PageRef, page: _Page) -> None:
        if page.cpu is not None or page.disk is not None:
            if page.gpu_event is not None:
                page.gpu_event.synchronize()
            self._gpu_free.append(page.gpu)
            self._gpu_refs.discard(ref)
            page.gpu, page.gpu_event = None, None
            page.gpu_stream = None
            self._counts["gpu_demotions"] += 1
            return
        slot = self._cpu_slot()
        try:
            with torch.cuda.stream(self._stream):
                if page.gpu_event is not None:
                    self._stream.wait_event(page.gpu_event)
                self.cpu.pages[slot].copy_(self.gpu[page.gpu], non_blocking=True)
                done = torch.cuda.Event()
                done.record(self._stream)
            done.synchronize()
        except BaseException:
            self.cpu.free.append(slot)
            raise
        self._gpu_free.append(page.gpu)
        self._gpu_refs.discard(ref)
        page.gpu, page.cpu, page.gpu_event = None, slot, None
        page.gpu_stream = None
        self._counts["gpu_demotions"] += 1

    def _cpu_slot(self) -> int:
        self.poll()
        used = self.cpu.capacity - len(self.cpu.free)
        if used >= max(1, int(self.cpu.capacity * self.config.high_watermark)):
            pending = sum(p.cpu is not None and p.pending is not None for p in self._pages.values())
            count = max(0, used - int(self.cpu.capacity * self.config.low_watermark) - pending)
            self._evict_cpu(count)
        while not self.cpu.free:
            self._evict_cpu(1)
            if not self.cpu.free:
                self.poll(wait=True)
        return self.cpu.free.pop()

    def _evict_cpu(self, count: int) -> None:
        if not count:
            return
        candidates = [(ref, p) for ref, p in self._pages.items()
                      if p.cpu is not None and p.pending is None and p.references > 0]
        selected = sorted(candidates, key=lambda item: (*self._score(item[1]), item[0].slot))[:count]
        dirty = []
        for ref, page in selected:
            if page.disk is not None or page.gpu is not None:
                self._drop_cpu(page)
            else:
                dirty.append((ref, page))
        if dirty:
            protected = {ref for ref, _ in dirty}
            available = (self.config.disk_bytes // self.page_bytes - len(self._disk_generations)
                         + len(self._disk_free) + len(self._disk_reclaimable(protected)))
            if available < len(dirty):
                self._counts["cpu_eviction_budget_clamps"] += 1
                if not available and not self.cpu.free and not self._tasks:
                    raise MemoryError("KV resident and SSD capacity exhausted")
                dirty = dirty[:available]
            if dirty:
                self._spill(dirty)

    def _drop_cpu(self, page: _Page) -> None:
        if page.host_event is not None:
            page.host_event.synchronize()
            page.host_event = None
        self.cpu.free.append(page.cpu)
        page.cpu = None

    def _spill(self, items: list[tuple[PageRef, _Page]]) -> None:
        while len(self._tasks) >= self.config.io_depth:
            self.poll(wait=True)
        assigned = []
        protected = {ref for ref, _ in items}
        try:
            for ref, page in items:
                page.disk = self._disk_slot(protected)
                assigned.append(page)
                begin = time.perf_counter_ns()
                page.checksum = hashlib.sha256(self.cpu.view(page.cpu)).digest()
                if self.config.trace:
                    self._counts["checksum_ns"] += time.perf_counter_ns() - begin
            future = self._io.submit([p.disk[0] * self.page_bytes for _, p in items],
                                     [self.cpu.view(p.cpu) for _, p in items], write=True)
        except BaseException:
            for page in assigned:
                self._disk_free.append(page.disk[0])
                page.disk = None
            raise
        for _, page in items:
            page.pending = future
        self._tasks.append(_Task(future, tuple(ref for ref, _ in items), True))
        self._counts["cpu_demotions"] += len(items)
        self._counts["peak_pending"] = max(self._counts["peak_pending"], len(self._tasks))

    def flush(self) -> None:
        """Explicitly establish SSD backing; normal append does not call this."""
        with self.lock:
            self._check()
            self.drain()
            if len(self._pages) > self.config.disk_bytes // self.page_bytes:
                raise MemoryError("KV SSD backing budget cannot hold a complete flush snapshot")
            for ref, page in list(self._pages.items()):
                if page.gpu is not None:
                    self._demote_gpu(ref, page)
                if page.disk is None and page.pending is None:
                    self._spill([(ref, page)])
            while self._tasks:
                self.poll(wait=True)

    def poll(self, wait: bool = False) -> None:
        with self.lock:
            self._check()
            if not self._tasks:
                return
            first = self._tasks[0].future
            for task in list(self._tasks):
                begin = time.perf_counter_ns()
                try:
                    result = self._io.poll(task.future, wait and task.future is first)
                    if result is None:
                        continue
                    self._tasks.remove(task)
                    self._complete(task, result)
                except Exception:
                    if task in self._tasks:
                        self._tasks.remove(task)
                    for ref in task.refs:
                        if ref in self._pages:
                            self._pages[ref].pending = None
                    self.failed = True
                    raise
                finally:
                    if wait:
                        self._counts["io_wait_ns"] += time.perf_counter_ns() - begin

    def _complete(self, task: _Task, result: IOResult) -> None:
        prefix = "write" if task.write else "read"
        self._counts[prefix + "_calls"] += result.calls
        self._counts["written_bytes" if task.write else "read_bytes"] += result.bytes
        self._counts["io_ns"] += result.elapsed_ns
        for ref in task.refs:
            page = self._pages[ref]
            page.pending = None
            if task.write:
                self._drop_cpu(page)
            else:
                begin = time.perf_counter_ns()
                actual = hashlib.sha256(self.io_pool.view(page.io)).digest()
                if self.config.trace:
                    self._counts["checksum_ns"] += time.perf_counter_ns() - begin
                if actual != page.checksum:
                    raise OSError(errno.EIO, "KV SSD checksum mismatch")
            if not page.references:
                self._reclaim(ref, page)

    def _recycle_io(self, exclude: set[PageRef]) -> None:
        for ref, page in self._pages.items():
            if ref not in exclude and page.io is not None and page.pending is None:
                if page.host_event is not None:
                    page.host_event.synchronize()
                    page.host_event = None
                self.io_pool.free.append(page.io)
                page.io = None
                return

    def prefetch(self, refs: list[PageRef], demand: bool = False) -> None:
        with self.lock:
            self._check()
            self.poll()
            selected: list[tuple[PageRef, _Page]] = []
            for ref in refs:
                if len(selected) >= self.config.prefetch_depth:
                    break
                self._check(ref)
                page = self._pages[ref]
                if any(value is not None for value in (page.gpu, page.cpu, page.io)):
                    continue
                if not self.io_pool.free and demand:
                    if self._tasks:
                        self.poll(wait=True)
                    self._recycle_io(set(refs))
                if not self.io_pool.free or len(self._tasks) >= self.config.io_depth:
                    break
                page.io = self.io_pool.free.pop()
                selected.append((ref, page))
            if selected:
                self._submit_reads(selected, demand)

    def _submit_reads(self, items: list[tuple[PageRef, _Page]], demand: bool) -> None:
        try:
            future = self._io.submit([p.disk[0] * self.page_bytes for _, p in items],
                                     [self.io_pool.view(p.io) for _, p in items], write=False)
        except BaseException:
            for _, page in items:
                self.io_pool.free.append(page.io)
                page.io = None
            raise
        for _, page in items:
            page.pending = future
        self._tasks.append(_Task(future, tuple(ref for ref, _ in items), False))
        self._counts["prefetched_pages"] += 0 if demand else len(items)
        self._counts["ssd_reads"] += len(items)
        self._counts["peak_pending"] = max(self._counts["peak_pending"], len(self._tasks))

    def gpu_slot(self, ref: PageRef) -> int | None:
        self._check(ref)
        page = self._pages[ref]
        self._touch(ref, page)
        self._counts["reads"] += 1
        self._counts["gpu_hits"] += int(page.gpu is not None)
        if page.gpu is not None and page.gpu_event is not None:
            stream = torch.cuda.current_stream(self.device)
            if stream.cuda_stream != page.gpu_stream:
                stream.wait_event(page.gpu_event)
        return page.gpu

    def gpu_slots(self, refs: list[PageRef]) -> tuple[list[tuple[int, int]], list[tuple[PageRef, int]]]:
        """Resolve one gather under the caller's store lock and CUDA stream."""
        self._check()
        hot, cold, waited = [], [], set()
        stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        for ordinal, ref in enumerate(refs):
            page = self._pages.get(ref)
            if page is None or page.references <= 0:
                raise KeyError("Released, stale or foreign page reference")
            self._touch(ref, page)
            if page.gpu is None:
                cold.append((ref, ordinal))
                continue
            hot.append((page.gpu, ordinal))
            event = page.gpu_event
            if event is not None and stream.cuda_stream != page.gpu_stream and id(event) not in waited:
                stream.wait_event(event)
                waited.add(id(event))
        self._counts["reads"] += len(refs)
        self._counts["gpu_hits"] += len(hot)
        return hot, cold

    def host_page(self, ref: PageRef) -> torch.Tensor:
        with self.lock:
            self._check(ref)
            page = self._pages[ref]
            if page.cpu is not None:
                self._counts["cpu_hits"] += 1
                return self.cpu.pages[page.cpu]
            while page.io is None:
                self.prefetch([ref], demand=True)
                if page.io is None:
                    if not self._tasks:
                        raise MemoryError("Demand read cannot acquire an I/O staging slot")
                    self.poll(wait=True)
            while page.pending is not None:
                self.poll(wait=True)
            if page.io is None:
                raise RuntimeError("Demand read has no staging slot")
            if self.cpu.free:
                slot = self.cpu.free.pop()
                self.cpu.pages[slot].copy_(self.io_pool.pages[page.io])
                page.cpu = slot
                self._counts["cpu_promotions"] += 1
                return self.cpu.pages[slot]
            return self.io_pool.pages[page.io]

    def promote(self, ref: PageRef, source: torch.Tensor, protected: set[PageRef]) -> None:
        """Admit measured reuse, without evicting hot pages in the current gather."""
        if (source.dtype != torch.uint8 or source.numel() != self.page_bytes
                or not source.is_contiguous() or source.device.type not in ("cpu", "cuda")):
            raise ValueError("GPU admission requires one contiguous packed page")
        with self.lock:
            self._check(ref)
            page = self._pages[ref]
            if not len(self.gpu) or page.gpu is not None:
                return
            if not self._gpu_free:
                try:
                    victim_ref, victim = self._gpu_victim(protected)
                except MemoryError:
                    return
                margin = math.log2(1.5) if self.config.policy == "reuse" else 0
                if self._gpu_key(page) <= self._gpu_key(victim) + margin:
                    self._counts["admission_rejections"] += 1
                    return
                self._demote_gpu(victim_ref, victim)
            slot = self._gpu_free[-1]
            self.gpu[slot].copy_(source, non_blocking=True)
            page.gpu_event = torch.cuda.Event()
            stream = torch.cuda.current_stream(self.device)
            page.gpu_event.record(stream)
            page.gpu_stream = stream.cuda_stream
            if source.device.type == "cpu":
                page.host_event = page.gpu_event
            page.gpu = self._gpu_free.pop()
            self._gpu_refs.add(ref)
            self._rank_gpu(ref, page)
            self._counts["gpu_promotions"] += 1

    def mark_used(self, refs: list[PageRef], event: torch.cuda.Event | None, host: bool = False) -> None:
        stream = torch.cuda.current_stream(self.device).cuda_stream if self.device.type == "cuda" else None
        for ref in refs:
            page = self._pages[ref]
            if host:
                page.host_event = event
            else:
                page.gpu_event = event
                page.gpu_stream = stream

    def lookup(self, identity: BlockIdentity) -> PageRef:
        with self.lock:
            self._check()
            ref = self._index[identity]
            self._check(ref)
            return ref

    def describe(self, ref: PageRef) -> dict[str, int | str | None]:
        with self.lock:
            self._check()
            if ref not in self._pages:
                raise KeyError("Released, stale or foreign page reference")
            page = self._pages[ref]
            if not page.references:
                state = PageState.RETIRED
            elif page.pending is not None:
                state = PageState.READ_PENDING if page.io is not None else PageState.WRITE_PENDING
            elif page.gpu is not None:
                state = PageState.GPU_READY
            elif page.cpu is not None:
                state = PageState.CPU_READY
            else:
                state = PageState.IO_READY if page.io is not None else PageState.SSD_READY
            return {"state": state.value, "references": page.references, "reads": page.reads,
                    "last_access_ns": page.last_access_ns, "gpu_slot": page.gpu, "cpu_slot": page.cpu,
                    "disk_slot": page.disk[0] if page.disk else None,
                    "disk_generation": page.disk[1] if page.disk else None}

    def drain(self) -> None:
        with self.lock:
            while self._tasks:
                self.poll(wait=True)

    def retain(self, ref: PageRef) -> None:
        with self.lock:
            self._check(ref)
            self._pages[ref].references += 1
            self._rank_gpu(ref, self._pages[ref])

    def release(self, ref: PageRef) -> None:
        with self.lock:
            if ref not in self._pages or self._pages[ref].references <= 0:
                raise KeyError("Released, stale or foreign page reference")
            page = self._pages[ref]
            page.references -= 1
            self._rank_gpu(ref, page)
            if not page.references:
                del self._index[page.identity]
                if page.pending is None:
                    self._reclaim(ref, page)

    def _reclaim(self, ref: PageRef, page: _Page) -> None:
        for event in (page.gpu_event, page.host_event):
            if event is not None:
                event.synchronize()
        for value, free in ((page.gpu, self._gpu_free), (page.cpu, self.cpu.free),
                            (page.io, self.io_pool.free)):
            if value is not None:
                free.append(value)
        if page.disk is not None:
            self._disk_free.append(page.disk[0])
        del self._pages[ref]
        self._gpu_refs.discard(ref)
        self._free_refs.append(ref.slot)

    def stats(self) -> dict[str, int | str]:
        with self.lock:
            pages = list(self._pages.values())
            metadata = (sys.getsizeof(self._pages) + sys.getsizeof(self._index)
                        + sys.getsizeof(self._gpu_refs) + sys.getsizeof(self._gpu_heap)
                        + sum(sys.getsizeof(item) for item in self._gpu_heap)
                        + sys.getsizeof(self._generations) + sys.getsizeof(self._disk_generations)
                        + sum(sys.getsizeof(ref) + sys.getsizeof(p) + sys.getsizeof(vars(p))
                              + sys.getsizeof(p.identity) for ref, p in self._pages.items()))
            return {**self._counts, "active_pages": sum(p.references > 0 for p in pages),
                    "retired_pages": sum(p.references == 0 for p in pages),
                    "page_references": sum(p.references for p in pages),
                    "shared_pages": sum(p.references > 1 for p in pages),
                    "reference_saved_bytes": sum(max(0, p.references - 1) for p in pages) * self.page_bytes,
                    "gpu_pool_bytes": self.gpu.numel(), "gpu_budget_bytes": self.config.gpu_bytes,
                    "gpu_pool_generation": self.gpu_generation, "cpu_pool_bytes": self.cpu.raw.numel(),
                    "disk_backed_pages": sum(p.disk is not None for p in pages),
                    "io_pool_bytes": self.io_pool.raw.numel(),
                    "gpu_resident_pages": sum(p.gpu is not None for p in pages),
                    "cpu_resident_pages": sum(p.cpu is not None for p in pages),
                    "ssd_backed_pages": sum(p.disk is not None for p in pages),
                    "pending_tasks": len(self._tasks), "workspace_bytes": self._workspace,
                    "checkpoint_bytes": self._checkpoint, "metadata_shallow_bytes": metadata,
                    "family_sessions": self.sessions, "io_backend": self._io.backend,
                    "heat_half_life": self.config.heat_half_life,
                    "fallback_reason": self._io.fallback_reason, "direct_io": int(self.config.direct)}

    def close(self) -> None:
        with self.lock:
            if self.closed:
                return
            try:
                self._io.close()
            finally:
                for ref, page in list(self._pages.items()):
                    self._reclaim(ref, page)
                self._tasks.clear()
                self._gpu_refs.clear()
                self._gpu_heap.clear()
                self.gpu = torch.empty((0, self.page_bytes), dtype=torch.uint8, device=self.device)
                for pool in (self.cpu, self.io_pool):
                    pool.pages = pool.raw = torch.empty(0, dtype=torch.uint8)
                    pool.free.clear()
                self.closed = True
