"""Single-stream, lossless batch LRU with fused CUDA gather and installation."""
from collections.abc import Callable
import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _gather_install(cache, incoming, output, metadata, WIDTH: tl.constexpr,
                    COUNT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    hit = tl.load(metadata + row)
    rank = tl.load(metadata + COUNT + row)
    target = tl.load(metadata + COUNT * 2 + row)
    # All hit slots are protected for the entire launch, including other CTAs.
    if hit >= 0:
        value = tl.load(cache + hit * WIDTH + column, column < WIDTH, 0)
    else:
        value = tl.load(incoming + rank * WIDTH + column, column < WIDTH, 0)
        tl.store(cache + target * WIDTH + column, value, column < WIDTH)
    tl.store(output + row * WIDTH + column, value, column < WIDTH)


class BatchLRU:
    """Bounded dense page table; each unique request must fit the GPU cache."""
    def __init__(self, groups: int, selected: int, capacity: int):
        if not 0 < selected <= capacity <= groups:
            raise ValueError("Require 0 < selected <= capacity <= groups")
        self.groups, self.selected = groups, selected
        self.table = np.full(groups, -1, dtype=np.int64)
        self.ids = np.full(capacity, -1, dtype=np.int64)
        self.ticks = np.zeros(capacity, dtype=np.int64)
        self.clock = 0

    def plan(self, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if (keys.dtype != np.int64 or keys.ndim != 1 or len(keys) != self.selected
                or keys.min() < 0 or keys.max() >= self.groups
                or len(np.unique(keys)) != len(keys)):
            raise ValueError("Expected unique in-range int64 group IDs")
        hits = self.table[keys].copy()
        misses = np.flatnonzero(hits < 0)
        protected = np.zeros(len(self.ids), dtype=bool)
        protected[hits[hits >= 0]] = True
        candidates = np.flatnonzero(~protected)
        victims = candidates[np.argsort(self.ticks[candidates], kind="stable")[:len(misses)]]
        old = self.ids[victims]
        self.table[old[old >= 0]] = -1
        self.ids[victims] = keys[misses]
        self.table[keys[misses]] = victims
        self.clock += 1
        self.ticks[self.table[keys]] = self.clock
        return hits, misses, victims


class FusedGpuPager:
    """Borrowed output stays valid until fetch; one host caller per pager."""
    def __init__(self, source: torch.Tensor, selected: int, capacity: int,
                 loader: Callable[[np.ndarray, torch.Tensor], None] | None = None):
        devices = ("cpu", "meta") if loader is not None else ("cpu",)
        if source.device.type not in devices or not source.is_contiguous() or source.ndim != 2:
            raise ValueError("Source must be a contiguous CPU matrix, or meta matrix with a loader")
        self.source = source
        self.loader = loader or self._pack_cpu
        self.policy = BatchLRU(len(source), selected, capacity)
        count = selected * source.shape[1] * source.element_size()
        raw = torch.empty(count + 4096, dtype=torch.uint8, pin_memory=True)
        offset = (-raw.data_ptr()) % 4096
        self.stage = raw[offset:offset + count].view(source.dtype).reshape(selected, source.shape[1])
        self.incoming = torch.empty_like(self.stage, device="cuda")
        self.output = torch.empty_like(self.incoming)
        self.cache = torch.empty((capacity, source.shape[1]), dtype=source.dtype, device="cuda")
        self.metadata = torch.empty((3, selected), dtype=torch.int64, pin_memory=True)
        self.device_metadata = torch.empty_like(self.metadata, device="cuda")
        self.done = torch.cuda.Event()
        self.pending = False
        self.failed = False
        self.hits = self.loaded = self.installed = 0

    def _pack_cpu(self, keys: np.ndarray, target: torch.Tensor) -> None:
        torch.index_select(self.source, 0, torch.from_numpy(keys), out=target)

    def fetch(self, keys: np.ndarray) -> torch.Tensor:
        if self.failed:
            raise RuntimeError("Pager failed previously; create a new instance")
        try:
            return self._fetch(keys)
        except Exception:
            self.failed = True
            raise

    def _fetch(self, keys: np.ndarray) -> torch.Tensor:
        if self.pending:
            self.done.synchronize()  # pinned staging cannot be reused during DMA
        hits, misses, victims = self.policy.plan(keys)
        meta = self.metadata.numpy()
        meta[0], meta[1], meta[2] = hits, 0, 0
        meta[1, misses] = np.arange(len(misses))
        meta[2, misses] = victims
        if len(misses):
            self.loader(keys[misses], self.stage[:len(misses)])
            self.incoming[:len(misses)].copy_(self.stage[:len(misses)], non_blocking=True)
        self.device_metadata.copy_(self.metadata, non_blocking=True)
        width, count = self.source.shape[1], len(keys)
        _gather_install[(count, triton.cdiv(width, 512))](
            self.cache, self.incoming, self.output, self.device_metadata, width, count, 512)
        self.done.record()
        self.pending = True
        self.hits += int(np.count_nonzero(hits >= 0))
        self.loaded += len(misses)
        self.installed += len(misses)
        return self.output
