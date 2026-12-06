"""Explicit Transformers full-attention cache backed by bounded live swap pages."""
from pathlib import Path

import torch
from transformers import PretrainedConfig
from transformers.cache_utils import Cache, CacheLayerMixin

from .live_store import LivePageStore, PageRef


class PagedLayer(CacheLayerMixin):
    is_sliding = False
    supports_early_init = False

    def __init__(self, store: LivePageStore, shape: tuple[int, int, int, int],
                 dtype: torch.dtype, max_tokens: int):
        super().__init__()
        self.store, self.shape, self.dtype = store, shape, dtype
        self.max_tokens = max_tokens
        self.pages: list[PageRef] = []
        self.length = self.tail_tokens = 0
        self.raw: torch.Tensor | None = None
        self.scratch: torch.Tensor | None = None

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.device = key_states.device
        self.raw = self._aligned_buffer()
        self.raw.zero_()
        self.scratch = self._aligned_buffer()
        self.is_initialized = True

    def _aligned_buffer(self) -> torch.Tensor:
        raw = torch.empty(self.store.page_bytes + 4096, dtype=torch.uint8)
        offset = (-raw.data_ptr()) % 4096
        return raw[offset:offset + self.store.page_bytes]

    def _pair(self, raw: torch.Tensor) -> torch.Tensor:
        elements = 2
        for size in self.shape:
            elements *= size
        return raw[:elements * torch.empty((), dtype=self.dtype).element_size()].view(
            self.dtype).reshape(2, *self.shape)

    def _validate(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        batch, heads, _, width = self.shape
        if (keys.ndim != 4 or keys.shape != values.shape or keys.shape[-2] <= 0
                or (keys.shape[0], keys.shape[1], keys.shape[3]) != (batch, heads, width)
                or keys.dtype != self.dtype or values.dtype != self.dtype
                or keys.device != values.device):
            raise ValueError("KV shape, dtype or device differs from the configured cache")
        if keys.requires_grad or values.requires_grad:
            raise RuntimeError("Paged KV cache requires inference_mode or no_grad")
        if self.is_initialized and keys.device != self.device:
            raise ValueError("Cannot move a live cache between devices")
        if self.length + keys.shape[-2] > self.max_tokens:
            raise MemoryError("KV sequence token budget exhausted")

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor,
               *args: object, **kwargs: object) -> tuple[torch.Tensor, torch.Tensor]:
        self._validate(key_states, value_states)
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        initial = self.length == 0
        self._append(key_states, value_states)
        if initial:
            return key_states, value_states
        history = self._materialize().to(self.device)
        return history[0], history[1]

    def _append(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        incoming = torch.empty((2, *keys.shape), dtype=self.dtype)
        incoming[0].copy_(keys)
        incoming[1].copy_(values)
        tail = self._pair(self.raw)
        position, count, page_tokens = 0, keys.shape[-2], self.shape[-2]
        while position < count:
            copied = min(count - position, page_tokens - self.tail_tokens)
            tail[..., self.tail_tokens:self.tail_tokens + copied, :].copy_(
                incoming[..., position:position + copied, :])
            position += copied
            self.tail_tokens += copied
            if self.tail_tokens == page_tokens:
                self.pages.append(self.store.write(memoryview(self.raw.numpy())))
                self.tail_tokens = 0
        self.length += count

    def _materialize(self) -> torch.Tensor:
        batch, heads, page_tokens, width = self.shape
        history = torch.empty((2, batch, heads, self.length, width), dtype=self.dtype,
                              pin_memory=self.device.type == "cuda")
        for index, ref in enumerate(self.pages):
            self.store.read_into(ref, memoryview(self.scratch.numpy()))
            history[..., index * page_tokens:(index + 1) * page_tokens, :].copy_(
                self._pair(self.scratch))
        if self.tail_tokens:
            history[..., -self.tail_tokens:, :].copy_(
                self._pair(self.raw)[..., :self.tail_tokens, :])
        return history

    def get_seq_length(self) -> int:
        return self.length

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.length + query_length, 0

    def get_max_length(self) -> int:
        return self.max_tokens

    def reset(self) -> None:
        for ref in self.pages:
            self.store.release(ref)
        self.pages.clear()
        self.raw = self.scratch = None
        self.length = self.tail_tokens = 0
        self.is_initialized = False

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        raise NotImplementedError("Beam search and cache batch reordering are unsupported")


class PagedCache(Cache):
    """Inference-only full-attention cache, one model caller/session per instance."""
    store_type = LivePageStore

    def __init__(self, config: PretrainedConfig, directory: Path, disk_bytes: int,
                 cpu_bytes: int = 0, page_tokens: int = 64, max_tokens: int = 16384,
                 dtype: torch.dtype = torch.bfloat16, batch_size: int = 1, direct: bool = False):
        if config.model_type not in ("qwen3", "llama"):
            raise ValueError("Only full-attention Qwen3 and Llama are currently validated")
        kinds = getattr(config, "layer_types", None)
        if kinds and set(kinds) != {"full_attention"}:
            raise ValueError("Sliding, sparse and hybrid attention need dedicated adapters")
        if min(page_tokens, max_tokens, batch_size) <= 0:
            raise ValueError("Page, sequence and batch budgets must be positive")
        if dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("Only float32, float16 and bfloat16 KV are supported")
        if getattr(config, "sliding_window", None):
            raise ValueError("Sliding-window attention is unsupported")
        width = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        shape = (batch_size, config.num_key_value_heads, page_tokens, width)
        payload = 2 * batch_size * shape[1] * page_tokens * width * torch.empty((), dtype=dtype).element_size()
        page_bytes = (payload + 4095) // 4096 * 4096
        self.store = self.store_type(directory, page_bytes, disk_bytes // page_bytes, cpu_bytes, direct)
        self.failed = self.closed = False
        super().__init__(layers=[PagedLayer(self.store, shape, dtype, max_tokens)
                                 for _ in range(config.num_hidden_layers)])

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int,
               *args: object, **kwargs: object) -> tuple[torch.Tensor, torch.Tensor]:
        if self.closed or self.failed:
            raise RuntimeError("Cache closed or previously failed; create a new session")
        try:
            if not 0 <= layer_idx < len(self.layers):
                raise ValueError("Invalid KV layer index")
            return super().update(key_states, value_states, layer_idx, *args, **kwargs)
        except Exception:
            self.failed = True
            raise

    def stats(self) -> dict[str, int]:
        tails = sum(layer.raw.untyped_storage().nbytes() + layer.scratch.untyped_storage().nbytes()
                    for layer in self.layers if layer.is_initialized)
        return {**self.store.stats(), "tail_and_scratch_bytes": tails,
                "tokens": self.get_seq_length()}

    def reset(self) -> None:
        if self.closed:
            raise RuntimeError("Cache is closed")
        super().reset()
        self.failed = False

    def close(self) -> None:
        if not self.closed:
            try:
                self.reset()
            finally:
                self.store.close()
                self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
