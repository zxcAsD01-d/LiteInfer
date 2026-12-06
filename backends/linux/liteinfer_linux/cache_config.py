"""Explicit budgets and identities for the experimental online tiered cache."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class CacheScope:
    model_revision: str
    tenant: str = "default"
    adapter: str = "none"
    rope: str = "model-default"
    state_kind: str = "full_attention"

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) and value for value in vars(self).values()):
            raise ValueError("Cache scope fields must be nonempty strings")

    def fingerprint(self) -> str:
        data = json.dumps(vars(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(data.encode()).hexdigest()


@dataclass(frozen=True)
class BlockIdentity:
    scope: str
    sequence: str
    layer: int
    start: int
    stop: int
    dtype: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class TieredCacheConfig:
    directory: Path
    gpu_bytes: int = 128 * 2**20
    cpu_bytes: int = 128 * 2**20
    disk_bytes: int = 1024 * 2**20
    io_bytes: int = 8 * 2**20
    workspace_bytes: int = 128 * 2**20
    checkpoint_bytes: int = 16 * 2**20
    max_pages: int = 131072
    page_tokens: int = 64
    max_tokens: int = 16384
    max_branches: int = 8
    max_checkpoints: int = 4
    prefetch_depth: int = 2
    io_depth: int = 8
    heat_half_life: int = 8192
    high_watermark: float = 0.90
    low_watermark: float = 0.75
    policy: Literal["lru", "reuse"] = "reuse"
    io_backend: Literal["auto", "posix", "native"] = "auto"
    native_library: Path | None = None
    direct: bool = False
    trace: bool = False

    def __post_init__(self) -> None:
        budgets = (self.gpu_bytes, self.cpu_bytes, self.disk_bytes, self.io_bytes,
                   self.workspace_bytes, self.checkpoint_bytes, self.max_checkpoints)
        counts = (self.max_pages, self.page_tokens, self.max_tokens, self.max_branches,
                  self.prefetch_depth, self.io_depth, self.heat_half_life)
        if any(type(value) is not int or value < 0 for value in budgets):
            raise ValueError("Budgets must be nonnegative integers")
        if any(type(value) is not int or value <= 0 for value in counts):
            raise ValueError("Page, sequence, branch and queue limits must be positive integers")
        if not 0 < self.low_watermark < self.high_watermark <= 1:
            raise ValueError("Require 0 < low_watermark < high_watermark <= 1")
        if self.policy not in ("lru", "reuse"):
            raise ValueError("Unknown eviction policy")
        if self.io_backend not in ("auto", "posix", "native"):
            raise ValueError("Unknown I/O backend")
        if self.io_backend == "native" and self.native_library is None:
            raise ValueError("Explicit native I/O requires a compiled library")
