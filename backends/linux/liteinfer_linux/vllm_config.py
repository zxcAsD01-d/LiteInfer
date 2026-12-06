"""Opt-in configuration for vLLM's native CPU prefix offload connector.

This reuses vLLM ownership, attention and transfer machinery. It does not
resize active vLLM GPU pools or claim LiteInfer acceleration of that engine.
"""
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class VllmCPUOffload:
    cpu_bytes: int
    policy: Literal["lru", "arc"] = "lru"

    def __post_init__(self) -> None:
        if type(self.cpu_bytes) is not int or self.cpu_bytes <= 0:
            raise ValueError("CPU offload budget must be a positive integer byte count")
        if self.policy not in ("lru", "arc"):
            raise ValueError("Use the native lru or arc policy")

    def as_dict(self) -> dict[str, object]:
        return {"kv_connector": "OffloadingConnector", "kv_role": "kv_both",
                "kv_connector_extra_config": {"cpu_bytes_to_use": self.cpu_bytes,
                    "spec_name": "CPUOffloadingSpec", "eviction_policy": self.policy}}

    def to_vllm(self):
        if version("vllm") != "0.34.0":
            raise RuntimeError("This offload recipe is validated against vllm==0.34.0 only")
        from vllm.config import KVTransferConfig
        return KVTransferConfig(**self.as_dict())


@dataclass(frozen=True)
class VllmSSDOffload(VllmCPUOffload):
    directory: Path = Path(".liteinfer/vllm-ssd")
    disk_bytes: int = 2**30
    depth: int = 8
    native_library: Path | None = None
    direct: bool = False
    checksum: bool = True
    workers: int = 4
    checksum_backend: Literal["auto", "native", "python"] = "auto"

    def __post_init__(self) -> None:
        super().__post_init__()
        if any(type(value) is not int or value <= 0 for value in (self.disk_bytes, self.depth, self.workers)):
            raise ValueError("SSD capacity and queue depth must be positive integers")
        if self.workers > self.depth:
            raise ValueError("I/O workers must not exceed queue depth")
        if self.checksum_backend not in ("auto", "native", "python"):
            raise ValueError("Checksum backend must be auto, native or python")
        if self.checksum and self.checksum_backend == "native" and self.native_library is None:
            raise ValueError("Native checksum requires a native library")
        if not isinstance(self.directory, Path):
            raise ValueError("SSD directory must be a Path")
        if self.native_library is not None and not isinstance(self.native_library, Path):
            raise ValueError("Native library must be a Path or None")

    def as_dict(self) -> dict[str, object]:
        tier = {"type": "LiteInferSSDTier", "module_path": "liteinfer_linux.vllm_ssd",
                "directory": str(self.directory.resolve()), "capacity_bytes": self.disk_bytes,
                "depth": self.depth, "direct": self.direct, "checksum": self.checksum,
                "workers": self.workers,
                "checksum_backend": self.checksum_backend,
                "io_backend": "native" if self.native_library is not None else "posix"}
        if self.native_library is not None:
            tier["native_library"] = str(self.native_library.resolve())
        return {"kv_connector": "OffloadingConnector", "kv_role": "kv_both",
                "kv_connector_extra_config": {"cpu_bytes_to_use": self.cpu_bytes,
                    "spec_name": "TieringOffloadingSpec", "eviction_policy": self.policy,
                    "secondary_tiers": [tier]}}
