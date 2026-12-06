"""Opt-in Transformers Cache: bounded online tiers and immutable agent snapshots."""
from dataclasses import dataclass, replace
from contextlib import nullcontext
import secrets

import numpy as np
import torch
from transformers import PretrainedConfig
from transformers.cache_utils import Cache

from .cache_config import BlockIdentity, CacheScope, TieredCacheConfig
from .hf_cache import PagedLayer
from .live_store import PageRef
from .managed_store import ManagedPageStore


@dataclass(frozen=True)
class _State:
    pages: tuple[PageRef, ...]
    length: int
    tail_tokens: int
    tail: torch.Tensor | None
    initialized: bool


class _PageTable:
    """Budgeted immutable-until-replaced GPU page map for one layer."""
    def __init__(self, store: ManagedPageStore, count: int):
        self.store, self.bytes = store, count * 32
        self.rows: list[tuple[int, int]] = []
        self.event: torch.cuda.Event | None = None
        self.uploads = self.hits = 0
        self.generation = -1
        store.reserve(self.bytes)
        try:
            self.host = torch.empty((2, count), dtype=torch.int64, pin_memory=True)
            self.array = self.host.numpy()
            self.device = torch.empty_like(self.host, device=store.device)
        except BaseException:
            store.unreserve(self.bytes)
            raise

    def resolve(self, rows: list[tuple[int, int]]) -> torch.Tensor:
        if rows == self.rows and self.generation == self.store.gpu_generation:
            self.hits += 1
            return self.device
        if self.event is not None:
            self.event.synchronize()
        for index, (slot, ordinal) in enumerate(rows):
            self.array[0, index], self.array[1, index] = slot, ordinal
        self.device.copy_(self.host, non_blocking=True)
        self.event = torch.cuda.Event()
        self.event.record(torch.cuda.current_stream(self.store.device))
        self.rows, self.uploads = rows, self.uploads + 1
        self.generation = self.store.gpu_generation
        return self.device

    def close(self) -> None:
        if self.event is not None:
            self.event.synchronize()
        self.store.unreserve(self.bytes)


class _Workspace:
    """One borrowed attention output per session, reused on one CUDA stream."""
    def __init__(self, store: ManagedPageStore, shape: tuple[int, ...], dtype: torch.dtype):
        self.store, self.shape, self.dtype = store, shape, dtype
        self.output = self.staging = self.metadata = self.device_metadata = None
        self.host_staging = self.host_array = None
        self.bytes = 0
        self.capacity = 0
        self.initialized = False
        self.event: torch.cuda.Event | None = None
        self.copy_ready: torch.cuda.Event | None = None
        self.stream: int | None = None
        self.tables: dict[int, _PageTable] = {}

    def bind_stream(self) -> None:
        if self.store.device.type == "cuda":
            stream = torch.cuda.current_stream(self.store.device).cuda_stream
            if self.stream is not None and self.stream != stream:
                raise RuntimeError("Use one CUDA caller stream per cache session")
            self.stream = stream

    def initialize(self, length: int) -> None:
        if not self.initialized:
            self._initialize_staging()
        if length > self.capacity:
            self._grow_output(length)

    def _initialize_staging(self) -> None:
        store, limits = self.store, self.store.config
        page_tokens = self.shape[-2]
        count = (limits.max_tokens + page_tokens - 1) // page_tokens
        cuda = store.device.type == "cuda"
        size = 2 * limits.prefetch_depth * store.page_bytes + count * 32 if cuda else 0
        store.reserve(size)
        try:
            if cuda:
                self.staging = torch.empty((limits.prefetch_depth, store.page_bytes),
                                           dtype=torch.uint8, device=store.device)
                self.host_staging = torch.empty((limits.prefetch_depth, store.page_bytes),
                                                dtype=torch.uint8, pin_memory=True)
                self.host_array = self.host_staging.numpy()
                self.metadata = torch.empty((2, count), dtype=torch.int64, pin_memory=True)
                self.device_metadata = torch.empty_like(self.metadata, device=store.device)
        except BaseException:
            self.output = self.staging = self.metadata = self.device_metadata = None
            self.host_staging = self.host_array = None
            store.unreserve(size)
            raise
        self.bytes = size
        self.initialized = True

    def _grow_output(self, length: int) -> None:
        batch, heads, tokens, width = self.shape
        capacity = min(self.store.config.max_tokens, max(tokens, 1 << (length - 1).bit_length()))
        elements = 2 * batch * heads * capacity * width
        size = elements * torch.empty((), dtype=self.dtype).element_size()
        old = self.output.numel() * self.output.element_size() if self.output is not None else 0
        self.store.reserve(size - old)
        try:
            if self.output is not None and self.store.device.type == "cuda":
                torch.cuda.current_stream(self.store.device).synchronize()
        except BaseException:
            self.store.unreserve(size - old)
            raise
        # Attention borrows this scratch only until the next update. No copy
        # is required; releasing it first avoids a double live-output peak.
        self.output = None
        self.capacity, self.bytes = 0, self.bytes - old
        try:
            self.output = torch.empty(elements, dtype=self.dtype, device=self.store.device)
        except BaseException:
            self.store.unreserve(size)
            raise
        self.capacity, self.bytes = capacity, self.bytes + size

    def scatter(self, source: torch.Tensor, rows: list[tuple[int, int]], output: torch.Tensor,
                append: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int] | None = None,
                layer: int | None = None) -> None:
        from .page_kernels import scatter_appended_pages, scatter_pages
        if not rows and append is None:
            return
        count = len(rows)
        metadata = self._metadata(rows, layer)
        batch, heads, tokens, width = self.shape
        elements = 2 * batch * heads * tokens * width
        span = torch.profiler.record_function("liteinfer.gather_kernel") if self.store.config.trace else nullcontext()
        with span:
            if append is None:
                scatter_pages(source.view(self.dtype), metadata, output, count,
                              elements, tokens, width, output.shape[-2])
            else:
                tail, keys, values, pages, tail_tokens = append
                scatter_appended_pages(source.view(self.dtype), metadata, output, count,
                                       elements, self.shape, pages, tail_tokens, tail, keys, values)

    def _metadata(self, rows: list[tuple[int, int]], layer: int | None) -> torch.Tensor:
        if not rows:
            return self.device_metadata
        if layer is not None:
            if layer not in self.tables:
                self.tables[layer] = _PageTable(self.store, self.metadata.shape[1])
            return self.tables[layer].resolve(rows)
        if self.event is not None:
            self.event.synchronize()
        meta = self.metadata.numpy()
        for index, (slot, ordinal) in enumerate(rows):
            meta[0, index], meta[1, index] = slot, ordinal
        self.device_metadata.copy_(self.metadata, non_blocking=True)
        self.event = torch.cuda.Event()
        self.event.record(torch.cuda.current_stream(self.store.device))
        return self.device_metadata

    def close(self) -> None:
        if self.event is not None:
            self.event.synchronize()
        if self.copy_ready is not None:
            self.copy_ready.synchronize()
        for table in self.tables.values():
            table.close()
        self.tables.clear()
        self.output = self.staging = self.metadata = self.device_metadata = None
        self.host_staging = self.host_array = None
        self.store.unreserve(self.bytes)
        self.bytes, self.event, self.stream = 0, None, None
        self.capacity, self.initialized = 0, False
        self.copy_ready = None

    def pack(self, refs: list[PageRef]) -> None:
        if self.copy_ready is not None:
            self.copy_ready.synchronize()
        span = torch.profiler.record_function("liteinfer.cpu_pack") if self.store.config.trace else nullcontext()
        with span:
            for slot, ref in enumerate(refs):
                np.copyto(self.host_array[slot], self.store.host_page(ref).numpy())
        span = torch.profiler.record_function("liteinfer.host_to_device") if self.store.config.trace else nullcontext()
        with span:
            self.staging[:len(refs)].copy_(self.host_staging[:len(refs)], non_blocking=True)
        self.copy_ready = torch.cuda.Event()
        self.copy_ready.record(torch.cuda.current_stream(self.store.device))


class _TieredLayer(PagedLayer):
    def __init__(self, store: ManagedPageStore, shape: tuple[int, ...], dtype: torch.dtype,
                 workspace: _Workspace, scope: str, layer: int, sequence: str):
        super().__init__(store, shape, dtype, store.config.max_tokens)
        self.workspace, self.scope, self.layer, self.sequence = workspace, scope, layer, sequence

    def _aligned_buffer(self) -> torch.Tensor:
        self.store.reserve(self.store.page_bytes)
        try:
            return torch.zeros(self.store.page_bytes, dtype=torch.uint8, device=self.store.device)
        except BaseException:
            self.store.unreserve(self.store.page_bytes)
            raise

    def lazy_initialization(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        if keys.device != self.store.device:
            raise ValueError("KV device differs from the configured tiered cache device")
        self.device = keys.device
        self.raw = self._aligned_buffer()
        self.is_initialized = True

    def update(self, keys: torch.Tensor, values: torch.Tensor,
               *args: object, **kwargs: object) -> tuple[torch.Tensor, torch.Tensor]:
        self.workspace.bind_stream()
        self._validate(keys, values)
        if not self.is_initialized:
            self.lazy_initialization(keys, values)
        initial = self.length == 0
        fused = (not initial and self.device.type == "cuda" and keys.shape[-2] == 1
                 and self.tail_tokens + 1 < self.shape[-2])
        span = torch.profiler.record_function("liteinfer.append") if self.store.config.trace else nullcontext()
        with span:
            if fused:
                self.length, self.tail_tokens = self.length + 1, self.tail_tokens + 1
            else:
                self._append(keys, values)
        if initial:
            return keys, values
        span = torch.profiler.record_function("liteinfer.materialize") if self.store.config.trace else nullcontext()
        with span:
            history = self._materialize((keys, values) if fused else None)
        return history[0], history[1]

    def _append(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        position, count, tokens = 0, keys.shape[-2], self.shape[-2]
        tail = self._pair(self.raw)
        while position < count:
            copied = min(count - position, tokens - self.tail_tokens)
            target = slice(self.tail_tokens, self.tail_tokens + copied)
            source = slice(position, position + copied)
            tail[0, ..., target, :].copy_(keys[..., source, :])
            tail[1, ..., target, :].copy_(values[..., source, :])
            position, self.tail_tokens = position + copied, self.tail_tokens + copied
            if self.tail_tokens == tokens:
                start = len(self.pages) * tokens
                identity = BlockIdentity(self.scope, self.sequence, self.layer, start, start + tokens,
                                         str(self.dtype), self.shape)
                self.pages.append(self.store.put(identity, self.raw))
                self.tail_tokens = 0
        self.length += count

    def _materialize(self, appended: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        self.workspace.initialize(self.length)
        batch, heads, tokens, width = self.shape
        elements = 2 * batch * heads * self.length * width
        output = self.workspace.output[:elements].view(2, batch, heads, self.length, width)
        with self.store.lock:
            if self.device.type == "cuda":
                self._cuda_pages(output, appended)
            else:
                for index, ref in enumerate(self.pages):
                    self.store.gpu_slot(ref)
                    output[..., index * tokens:(index + 1) * tokens, :].copy_(
                        self._pair(self.store.host_page(ref)))
            if self.tail_tokens and appended is None:
                output[..., -self.tail_tokens:, :].copy_(self._pair(self.raw)[..., :self.tail_tokens, :])
        return output

    def _cuda_pages(self, output: torch.Tensor, appended: tuple[torch.Tensor, torch.Tensor] | None) -> None:
        hot, cold = self.store.gpu_slots(self.pages)
        append = None if appended is None else (self.raw.view(self.dtype), *appended,
                                               len(self.pages), self.tail_tokens)
        self.workspace.scatter(self.store.gpu, hot, output, append, self.layer)
        done = torch.cuda.Event()
        done.record(torch.cuda.current_stream(self.device))
        self.store.mark_used([self.pages[index] for _, index in hot], done)
        depth = self.store.config.prefetch_depth
        for start in range(0, len(cold), depth):
            rows = cold[start:start + depth]
            self.store.prefetch([ref for ref, _ in rows], demand=True)
            self.workspace.pack([ref for ref, _ in rows])
            self.workspace.scatter(self.workspace.staging,
                                   [(slot, ordinal) for slot, (_, ordinal) in enumerate(rows)], output)
            protected = {self.pages[index] for _, index in hot}
            for slot, (ref, _) in enumerate(rows):
                self.store.promote(ref, self.workspace.staging[slot], protected)
                protected.add(ref)
            self.store.prefetch([ref for ref, _ in cold[start + depth:start + 2 * depth]])

    def reset(self) -> None:
        for ref in self.pages:
            self.store.release(ref)
        self.pages.clear()
        if self.raw is not None:
            self.store.unreserve(self.store.page_bytes)
        self.raw = self.scratch = None
        self.length = self.tail_tokens = 0
        self.is_initialized = False


class TieredCache(Cache):
    """Inference-only Qwen3/Llama adapter; no framework source modifications.

    One caller/stream per session. Attention outputs borrow a session workspace
    until the next layer update. Forks get separate workspaces and private tails.
    """
    def __init__(self, config: PretrainedConfig, limits: TieredCacheConfig, scope: CacheScope,
                 dtype: torch.dtype = torch.bfloat16, batch_size: int = 1, device: str = "cuda"):
        shape, page_bytes = self._geometry(config, limits, dtype, batch_size)
        working_pages = (limits.max_tokens + limits.page_tokens - 1) // limits.page_tokens * config.num_hidden_layers
        limits = replace(limits, heat_half_life=max(limits.heat_half_life, working_pages * 8))
        target = torch.device(device)
        if target.type == "cuda" and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        self.store = ManagedPageStore(limits, page_bytes, target)
        try:
            self.store.open_session()
            self._initialize(shape, dtype, scope.fingerprint(), config.num_hidden_layers)
        except BaseException:
            self.store.close()
            raise

    @staticmethod
    def _geometry(config: PretrainedConfig, limits: TieredCacheConfig, dtype: torch.dtype, batch: int):
        if config.model_type not in ("qwen3", "llama") or getattr(config, "sliding_window", None):
            raise ValueError("Only full-attention Qwen3/Llama are currently supported")
        kinds = getattr(config, "layer_types", None)
        if kinds and set(kinds) != {"full_attention"}:
            raise ValueError("Sparse, sliding and hybrid states require dedicated adapters")
        if batch <= 0 or dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("Invalid batch size or unsupported KV dtype")
        width = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        if min(config.num_hidden_layers, config.num_key_value_heads, width) <= 0:
            raise ValueError("KV model geometry must be positive")
        shape = (batch, config.num_key_value_heads, limits.page_tokens, width)
        size = 2 * math_product(shape) * torch.empty((), dtype=dtype).element_size()
        return shape, (size + 4095) // 4096 * 4096

    def _initialize(self, shape: tuple[int, ...], dtype: torch.dtype, scope: str, layers: int) -> None:
        self.closed = self.failed = False
        self._scope, self._sequence = scope, secrets.token_hex(16)
        self.workspace = _Workspace(self.store, shape, dtype)
        Cache.__init__(self, layers=[_TieredLayer(self.store, shape, dtype, self.workspace, scope,
                                                 index, self._sequence) for index in range(layers)])
        self._checkpoints: dict[str, tuple[_State, ...]] = {}
        self._events = dict(fork_hits=0, fork_reused_pages=0, rollback_hits=0,
                            rollback_misses=0, rollback_reused_pages=0, cropped_tokens=0,
                            workspace_releases=0)
        self.store.register_client(self)

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int,
               *args: object, **kwargs: object) -> tuple[torch.Tensor, torch.Tensor]:
        with self.store.lock:
            if self.closed or self.failed:
                raise RuntimeError("Cache is closed or failed")
            try:
                self.store._check()
                if not 0 <= layer_idx < len(self.layers):
                    raise ValueError("Invalid KV layer index")
                result = super().update(key_states, value_states, layer_idx, *args, **kwargs)
                next_layer = self.layers[(layer_idx + 1) % len(self.layers)]
                self.store.prefetch(next_layer.pages)
                return result
            except Exception:
                self.failed = True
                raise

    @property
    def at_forward_boundary(self) -> bool:
        return not self.closed and not self.failed and len({layer.length for layer in self.layers}) == 1

    def resize_gpu_budget(self, gpu_bytes: int) -> dict[str, int]:
        """Resize this family's shared page pool, not the whole model budget."""
        with self.store.lock:
            self._ready()
            return self.store.resize_gpu_budget(gpu_bytes)

    def release_workspace(self) -> int:
        """Park a completed session, keeping its KV, tails and snapshots.

        Call after the model forward returns. The next forward recreates its
        scratch; concurrent sessions keep their own independent workspaces.
        """
        with self.store.lock:
            self._ready()
            self._synchronize()
            released = self.workspace.bytes + sum(table.bytes for table in self.workspace.tables.values())
            self.workspace.close()
            self._events["workspace_releases"] += 1
            return released

    def _ready(self) -> None:
        if self.closed or self.failed or self.store.failed:
            raise RuntimeError("Cache is closed or failed")
        self.workspace.bind_stream()
        if len({layer.length for layer in self.layers}) != 1:
            raise RuntimeError("Snapshot operations require a complete model forward boundary")

    def _capture(self, clone: bool = False) -> tuple[_State, ...]:
        return tuple(_State(tuple(layer.pages), layer.length, layer.tail_tokens,
                            layer.raw.clone() if clone and layer.tail_tokens else
                            layer.raw if layer.tail_tokens else None, layer.is_initialized)
                     for layer in self.layers)

    def _retain(self, states: tuple[_State, ...]) -> None:
        held = []
        try:
            for state in states:
                for ref in state.pages:
                    self.store.retain(ref)
                    held.append(ref)
        except BaseException:
            for ref in held:
                self.store.release(ref)
            raise

    def checkpoint(self, name: str) -> int:
        self._ready()
        if not name or name in self._checkpoints:
            raise ValueError("Checkpoint names must be nonempty and unique")
        if len(self._checkpoints) >= self.store.config.max_checkpoints:
            raise MemoryError("KV checkpoint count budget exhausted")
        size = sum(self.store.page_bytes for layer in self.layers if layer.tail_tokens)
        self.store.reserve(size, checkpoint=True)
        retained = False
        try:
            states = self._capture(clone=True)
            self._retain(states)
            retained = True
            self._synchronize()
        except BaseException:
            if retained:
                for state in states:
                    for ref in state.pages:
                        self.store.release(ref)
            self.store.unreserve(size, checkpoint=True)
            raise
        self._checkpoints[name] = states
        return self.get_seq_length()

    def _lookup(self, name: str) -> tuple[_State, ...]:
        try:
            return self._checkpoints[name]
        except KeyError:
            self._events["rollback_misses"] += 1
            raise KeyError("Checkpoint is absent from this session") from None

    def _synchronize(self) -> None:
        if self.store.device.type == "cuda":
            torch.cuda.current_stream(self.store.device).synchronize()

    def _install(self, states: tuple[_State, ...]) -> None:
        prepared = []
        retained = False
        try:
            for layer, state in zip(self.layers, states):
                raw = layer._aligned_buffer() if state.initialized else None
                prepared.append(raw)
                if state.tail is not None:
                    raw.copy_(state.tail, non_blocking=True)
            self._synchronize()
            self._retain(states)
            retained = True
        finally:
            if not retained:
                self.store.unreserve(sum(self.store.page_bytes for raw in prepared if raw is not None))
        self._sequence = secrets.token_hex(16)
        for layer, state, raw in zip(self.layers, states, prepared):
            layer.reset()
            layer.raw, layer.sequence = raw, self._sequence
            layer.pages = list(state.pages)
            layer.length, layer.tail_tokens = state.length, state.tail_tokens
            layer.is_initialized = state.initialized
            if state.initialized:
                layer.device = self.store.device

    def rollback(self, name: str) -> int:
        self._ready()
        states = self._lookup(name)
        self._install(states)
        self._events["rollback_hits"] += 1
        self._events["rollback_reused_pages"] += sum(len(state.pages) for state in states)
        return self.get_seq_length()

    def fork(self, checkpoint: str | None = None):
        self._ready()
        states = self._capture() if checkpoint is None else self._lookup(checkpoint)
        self._synchronize()
        self.store.open_session()
        child = object.__new__(type(self))
        child.store = self.store
        try:
            layer = self.layers[0]
            child._initialize(layer.shape, layer.dtype, self._scope, len(self.layers))
            child._install(states)
        except BaseException:
            if hasattr(child, "layers"):
                child.close()
            else:
                self.store.close_session()
            raise
        self._events["fork_hits"] += 1
        self._events["fork_reused_pages"] += sum(len(state.pages) for state in states)
        return child

    def release_checkpoint(self, name: str) -> None:
        if self.closed:
            raise RuntimeError("Cache is closed")
        states = self._checkpoints.pop(name)
        for state in states:
            for ref in state.pages:
                self.store.release(ref)
        size = sum(self.store.page_bytes for state in states if state.tail is not None)
        self.store.unreserve(size, checkpoint=True)

    def _cropped_state(self, layer: _TieredLayer, count: int) -> tuple[_State, int]:
        length = max(0, layer.length - count)
        complete, tail = divmod(length, layer.shape[-2])
        raw, owned = None, 0
        if tail:
            if complete < len(layer.pages):
                ref = layer.pages[complete]
                slot = self.store.gpu_slot(ref)
                raw = self.store.gpu[slot] if slot is not None else self.store.host_page(ref)
                self.store.reserve(self.store.page_bytes)
                try:
                    raw = raw.clone()
                except BaseException:
                    self.store.unreserve(self.store.page_bytes)
                    raise
                owned = self.store.page_bytes
            else:
                raw = layer.raw
        return _State(tuple(layer.pages[:complete]), length, tail, raw, length > 0), owned

    def crop(self, tokens_to_remove: int) -> None:
        self._ready()
        if type(tokens_to_remove) is not int or tokens_to_remove > 0:
            raise ValueError("Transformers 5.23 crop(-n) removes n tokens")
        if not tokens_to_remove:
            return
        with self.store.lock:
            count = min(-tokens_to_remove, self.get_seq_length())
            states, temporary = [], 0
            try:
                for layer in self.layers:
                    state, size = self._cropped_state(layer, count)
                    states.append(state)
                    temporary += size
                self._install(tuple(states))
            finally:
                self.store.unreserve(temporary)
        self._events["cropped_tokens"] += count

    def stats(self) -> dict[str, int | str]:
        return {**self.store.stats(), **self._events, "tokens": self.get_seq_length(),
                "checkpoints": len(self._checkpoints), "scope": self._scope,
                "page_table_uploads": sum(table.uploads for table in self.workspace.tables.values()),
                "page_table_hits": sum(table.hits for table in self.workspace.tables.values()),
                "output_capacity_tokens": self.workspace.capacity,
                "gather_backend": "triton" if self.store.device.type == "cuda" else "torch"}

    def reset(self) -> None:
        if self.closed:
            raise RuntimeError("Cache is closed")
        for name in list(self._checkpoints):
            self.release_checkpoint(name)
        for layer in self.layers:
            layer.reset()
        self.workspace.close()
        self._sequence = secrets.token_hex(16)
        for layer in self.layers:
            layer.sequence = self._sequence
        self.failed = False

    def close(self) -> None:
        if not self.closed:
            try:
                self.reset()
            finally:
                self.closed = True
                self.store.unregister_client(self)
                self.store.close_session()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def math_product(values: tuple[int, ...]) -> int:
    result = 1
    for value in values:
        result *= value
    return result
