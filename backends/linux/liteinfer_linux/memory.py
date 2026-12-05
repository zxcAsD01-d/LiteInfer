"""Preallocated CPU/GPU copy and explicitly warm filesystem load benchmarks."""
import mmap
from pathlib import Path
import tempfile

import torch

from .common import interleaved, summarize


def transfer_benchmark(sizes_mib: list[int], trials: int) -> list[dict[str, object]]:
    results = []
    for size in sizes_mib:
        count = size * 1024**2
        pageable = torch.full((count,), 37, dtype=torch.uint8)
        pinned = pageable.pin_memory()
        device = pageable.cuda()
        back_pageable = torch.empty_like(pageable)
        back_pinned = torch.empty_like(pinned, pin_memory=True)
        cases = {"pageable_h2d": lambda: device.copy_(pageable, non_blocking=True),
                 "pinned_h2d": lambda: device.copy_(pinned, non_blocking=True),
                 "pageable_d2h": lambda: back_pageable.copy_(device, non_blocking=True),
                 "pinned_d2h": lambda: back_pinned.copy_(device, non_blocking=True)}
        samples = interleaved(cases, trials)
        if not torch.equal(back_pageable, pageable) or not torch.equal(back_pinned, pageable):
            raise RuntimeError("CUDA transfer changed the payload")
        results.append({"size_mib": size, "correct": True,
                        "cases": {key: summarize(value, count) for key, value in samples.items()}})
    return results


def _read_into(path: Path, view: memoryview, target: torch.Tensor,
               staging: torch.Tensor) -> None:
    with path.open("rb", buffering=0) as file:
        offset = 0
        while offset < len(view):
            loaded = file.readinto(view[offset:])
            if not loaded:
                raise EOFError("Short cache payload read")
            offset += loaded
    target.copy_(staging, non_blocking=True)


def file_benchmark(directory: Path, size_mib: int, trials: int) -> dict[str, object]:
    directory.mkdir(parents=True, exist_ok=True)
    count = size_mib * 1024**2
    source = torch.full((count,), 53, dtype=torch.uint8)
    pageable = torch.empty_like(source)
    pinned = torch.empty_like(source, pin_memory=True)
    gpu = torch.empty_like(source, device="cuda")
    with tempfile.TemporaryDirectory(prefix="kv-file-", dir=directory) as temporary:
        path = Path(temporary) / "payload.bin"
        with path.open("wb", buffering=0) as file:
            written = file.write(memoryview(source.numpy()))
            if written != count:
                raise OSError("Short cache payload write")
        samples = _file_cases(path, pageable, pinned, gpu, trials)
    if not torch.equal(gpu.cpu(), source):
        raise RuntimeError("Filesystem load changed the payload")
    return {"size_mib": size_mib, "correct": True, "filesystem": str(directory),
            "cache_state": "warm OS page cache; no cold NAND or model-loading claim",
            "cases": {key: summarize(value, count) for key, value in samples.items()}}


def _file_cases(path: Path, pageable: torch.Tensor, pinned: torch.Tensor,
                gpu: torch.Tensor, trials: int) -> dict[str, list[float]]:
    page_view, pin_view = memoryview(pageable.numpy()), memoryview(pinned.numpy())
    with path.open("r+b") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as mapped:
        source = torch.frombuffer(mapped, dtype=torch.uint8)

        def mapped_copy() -> None:
            pinned.copy_(source)
            gpu.copy_(pinned, non_blocking=True)

        cases = {"readinto_pageable_h2d": lambda: _read_into(path, page_view, gpu, pageable),
                 "readinto_pinned_h2d": lambda: _read_into(path, pin_view, gpu, pinned),
                 "mmap_pinned_h2d": mapped_copy}
        samples = interleaved(cases, trials)
        del source
    return samples
