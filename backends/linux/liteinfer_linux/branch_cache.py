"""Explicit same-session forks/checkpoints with immutable shared KV pages."""
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import PretrainedConfig
from transformers.cache_utils import Cache

from .hf_cache import PagedCache, PagedLayer
from .live_store import PageRef
from .shared_store import SharedPageStore


@dataclass(frozen=True)
class _LayerState:
    pages: tuple[PageRef, ...]
    length: int
    tail_tokens: int
    tail: torch.Tensor | None
    device: torch.device | None


class _BranchLayer(PagedLayer):
    coalesce_reads = True

    def _materialize(self) -> torch.Tensor:
        if not self.coalesce_reads:
            return super()._materialize()
        batch, heads, page_tokens, width = self.shape
        history = torch.empty((2, batch, heads, self.length, width), dtype=self.dtype,
                              pin_memory=self.device.type == "cuda")
        batch_pages = max(1, 2**20 // self.store.page_bytes)
        raw = torch.empty(batch_pages * self.store.page_bytes + 4096, dtype=torch.uint8)
        offset = (-raw.data_ptr()) % 4096
        raw = raw[offset:offset + batch_pages * self.store.page_bytes]
        for start in range(0, len(self.pages), batch_pages):
            refs = self.pages[start:start + batch_pages]
            used = raw[:len(refs) * self.store.page_bytes]
            self.store.read_many_into(refs, memoryview(used.numpy()))
            for index in range(len(refs)):
                page = raw[index * self.store.page_bytes:(index + 1) * self.store.page_bytes]
                begin = (start + index) * page_tokens
                history[..., begin:begin + page_tokens, :].copy_(self._pair(page))
        if self.tail_tokens:
            history[..., -self.tail_tokens:, :].copy_(
                self._pair(self.raw)[..., :self.tail_tokens, :])
        return history


class BranchingCache(PagedCache):
    """Forks share immutable full pages; each caller owns its partial tail."""
    store_type = SharedPageStore

    def __init__(self, config: PretrainedConfig, directory: Path, disk_bytes: int,
                 cpu_bytes: int = 0, page_tokens: int = 64, max_tokens: int = 16384,
                 dtype: torch.dtype = torch.bfloat16, batch_size: int = 1, direct: bool = False,
                 max_branches: int = 8, max_checkpoints: int = 4, checkpoint_bytes: int = 16 * 2**20,
                 coalesce_reads: bool = True):
        if max_branches < 1 or max_checkpoints < 0 or checkpoint_bytes < 0:
            raise ValueError("Invalid branch or checkpoint budget")
        super().__init__(config, directory, disk_bytes, cpu_bytes, page_tokens,
                         max_tokens, dtype, batch_size, direct)
        self.store.session_limit = max_branches
        self.store.open_session()
        self.layers = [_BranchLayer(self.store, layer.shape, layer.dtype, layer.max_tokens)
                       for layer in self.layers]
        for layer in self.layers:
            layer.coalesce_reads = coalesce_reads
        self._initialize_checkpoints(max_checkpoints, checkpoint_bytes)

    def _initialize_checkpoints(self, count: int, budget: int) -> None:
        self._checkpoints: dict[str, tuple[_LayerState, ...]] = {}
        self.max_checkpoints, self.checkpoint_bytes = count, budget
        self._events = dict(fork_hits=0, rollback_hits=0, rollback_misses=0,
                            fork_reused_pages=0, rollback_reused_pages=0, cropped_tokens=0)

    def _check_ready(self) -> None:
        if self.closed or self.failed:
            raise RuntimeError("Cache closed or previously failed; reset or create a session")
        if len({layer.length for layer in self.layers}) != 1:
            raise RuntimeError("Fork/checkpoint/crop requires a complete model forward boundary")

    def _capture(self, clone_tail: bool = False) -> tuple[_LayerState, ...]:
        return tuple(_LayerState(tuple(layer.pages), layer.length, layer.tail_tokens,
                                 layer.raw.clone() if clone_tail and layer.tail_tokens else
                                 layer.raw if layer.tail_tokens else None,
                                 layer.device if layer.is_initialized else None)
                     for layer in self.layers)

    @staticmethod
    def _pages(states: tuple[_LayerState, ...]) -> list[PageRef]:
        return [ref for state in states for ref in state.pages]

    def _retain(self, refs: list[PageRef]) -> None:
        held = []
        try:
            for ref in refs:
                self.store.retain(ref)
                held.append(ref)
        except Exception:
            for ref in held:
                self.store.release(ref)
            raise

    def _install(self, states: tuple[_LayerState, ...]) -> None:
        prepared = [self._prepare(layer, state) for layer, state in zip(self.layers, states)]
        self._retain(self._pages(states))
        for layer, state, (raw, scratch) in zip(self.layers, states, prepared):
            layer.reset()
            layer.pages = list(state.pages)
            layer.length, layer.tail_tokens = state.length, state.tail_tokens
            layer.raw, layer.scratch = raw, scratch
            layer.is_initialized = state.device is not None
            if state.device is not None:
                layer.device = state.device

    @staticmethod
    def _prepare(layer: PagedLayer, state: _LayerState):
        if state.device is None:
            return None, None
        raw, scratch = layer._aligned_buffer(), layer._aligned_buffer()
        if state.tail is not None:
            raw.copy_(state.tail)
        else:
            raw.zero_()
        return raw, scratch

    def checkpoint(self, name: str) -> int:
        self._check_ready()
        if not name or name in self._checkpoints:
            raise ValueError("Checkpoint names must be nonempty and unique in this session")
        needed = sum(self.store.page_bytes for layer in self.layers if layer.tail_tokens)
        if (len(self._checkpoints) >= self.max_checkpoints
                or self._checkpoint_memory() + needed > self.checkpoint_bytes):
            raise MemoryError("KV checkpoint budget exhausted")
        states = self._capture(clone_tail=True)
        self._retain(self._pages(states))
        self._checkpoints[name] = states
        return self.get_seq_length()

    def _lookup(self, name: str) -> tuple[_LayerState, ...]:
        try:
            return self._checkpoints[name]
        except KeyError:
            self._events["rollback_misses"] += 1
            raise KeyError("No checkpoint with this name in the current session") from None

    def rollback(self, name: str) -> int:
        self._check_ready()
        states = self._lookup(name)
        try:
            self._install(states)
        except Exception:
            self.failed = True
            raise
        self._events["rollback_hits"] += 1
        self._events["rollback_reused_pages"] += len(self._pages(states))
        return self.get_seq_length()

    def fork(self, checkpoint: str | None = None):
        self._check_ready()
        states = self._capture() if checkpoint is None else self._lookup(checkpoint)
        child = object.__new__(type(self))
        child.store, child.failed, child.closed = self.store, False, False
        Cache.__init__(child, layers=[_BranchLayer(self.store, layer.shape, layer.dtype, layer.max_tokens)
                                     for layer in self.layers])
        for source, target in zip(self.layers, child.layers):
            target.coalesce_reads = source.coalesce_reads
        child._initialize_checkpoints(self.max_checkpoints, self.checkpoint_bytes)
        self.store.open_session()
        try:
            child._install(states)
        except Exception:
            child.close()
            raise
        self._events["fork_hits"] += 1
        self._events["fork_reused_pages"] += len(self._pages(states))
        return child

    def release_checkpoint(self, name: str) -> None:
        if self.closed:
            raise RuntimeError("Cache is closed")
        states = self._checkpoints.pop(name)
        for ref in self._pages(states):
            self.store.release(ref)

    def _cropped_state(self, layer: PagedLayer, count: int) -> _LayerState:
        length = max(0, layer.length - count)
        complete, tail = divmod(length, layer.shape[-2])
        raw = None
        if tail:
            if complete < len(layer.pages):
                self.store.read_into(layer.pages[complete], memoryview(layer.scratch.numpy()))
                raw = layer.scratch.clone()
            else:
                raw = layer.raw
        device = layer.device if layer.is_initialized and length else None
        return _LayerState(tuple(layer.pages[:complete]), length, tail, raw, device)

    def crop(self, tokens_to_remove: int) -> None:
        """Transformers 5.23: crop(-n) removes n tokens; positive sizes are rejected."""
        self._check_ready()
        if not isinstance(tokens_to_remove, int) or tokens_to_remove > 0:
            raise ValueError("Use crop(-n) to remove n tokens; positive sizes are unsupported")
        if tokens_to_remove == 0:
            return
        count = min(abs(tokens_to_remove), self.get_seq_length())
        try:
            states = tuple(self._cropped_state(layer, count) for layer in self.layers)
            self._install(states)
        except Exception:
            self.failed = True
            raise
        self._events["cropped_tokens"] += count

    def _checkpoint_memory(self) -> int:
        return sum(state.tail.numel() * state.tail.element_size()
                   for states in self._checkpoints.values() for state in states if state.tail is not None)

    def stats(self) -> dict[str, int]:
        return {**super().stats(), **self._events,
                "checkpoints": len(self._checkpoints),
                "checkpoint_tail_bytes": self._checkpoint_memory()}

    def reset(self) -> None:
        if self.closed:
            raise RuntimeError("Cache is closed")
        for name in list(self._checkpoints):
            self.release_checkpoint(name)
        super().reset()

    def close(self) -> None:
        if not self.closed:
            try:
                self.reset()
            finally:
                self.closed = True
                self.store.close_session()
