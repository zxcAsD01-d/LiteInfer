"""Lossless selection reordering and host packing for a single QSA layer."""
from collections.abc import Callable

import numpy as np
import torch

from .common import interleaved, summarize
from .geometry import Geometry
from .traces import access_trace, bubble_order, read_amplification


def source_tensor(groups: int, geometry: Geometry) -> torch.Tensor:
    row = torch.arange(geometry.elements_per_group, dtype=torch.int32) % 97
    ids = torch.arange(groups, dtype=torch.int32).reshape(-1, 1) % 89
    result = ((ids + row).to(torch.bfloat16) / 128).contiguous()
    identifiers = torch.arange(groups, dtype=torch.int32)
    result[:, 0] = (identifiers % 128).to(torch.bfloat16)
    result[:, 1] = (identifiers // 128).to(torch.bfloat16)
    return result


def sorting_benchmark(keys: np.ndarray, trials: int) -> dict[str, object]:
    cases = {"bubble": lambda: bubble_order(keys),
             "numpy_argsort": lambda: np.argsort(keys, kind="stable"),
             "python_sorted": lambda: sorted(range(len(keys)), key=lambda index: int(keys[index]))}
    samples = interleaved(cases, trials, cuda=False)
    expected = np.sort(keys)
    for operation in cases.values():
        order = operation()
        if not np.array_equal(keys[order], expected):
            raise RuntimeError("Selection sorting lost or changed group IDs")
    return {"groups": len(keys), "correct": True,
            "cases": {key: summarize(value) for key, value in samples.items()}}


class Packer:
    def __init__(self, source: torch.Tensor, selected: int):
        self.source = source
        shape = (selected, source.shape[1])
        self.pageable = torch.empty(shape, dtype=source.dtype)
        self.pinned = torch.empty(shape, dtype=source.dtype, pin_memory=True)
        self.device = torch.empty(shape, dtype=source.dtype, device="cuda")
        self.output = torch.empty_like(self.device)

    def direct(self, keys: np.ndarray, pinned: bool) -> torch.Tensor:
        stage = self.pinned if pinned else self.pageable
        torch.index_select(self.source, 0, torch.from_numpy(keys), out=stage)
        self.output.copy_(stage, non_blocking=True)
        return self.output

    def sorted(self, keys: np.ndarray, sorter: Callable[[np.ndarray], np.ndarray]) -> torch.Tensor:
        order = sorter(keys)
        inverse = np.argsort(order)
        torch.index_select(self.source, 0, torch.from_numpy(keys[order]), out=self.pinned)
        self.device.copy_(self.pinned, non_blocking=True)
        torch.index_select(self.device, 0, torch.from_numpy(inverse).cuda(), out=self.output)
        return self.output


def packing_benchmark(geometry: Geometry, context_tokens: int, trials: int, seed: int) -> dict[str, object]:
    groups = context_tokens // geometry.group_tokens
    keys = access_trace(groups, geometry.selected_groups, 4, seed, "uniform")[0]
    source = source_tensor(groups, geometry)
    packer = Packer(source, len(keys))
    cases = {"pageable_pack": lambda: packer.direct(keys, False),
             "pinned_pack": lambda: packer.direct(keys, True),
             "sorted_pinned_pack": lambda: packer.sorted(keys, np.argsort),
             "bubble_pinned_pack": lambda: packer.sorted(keys, bubble_order)}
    samples = interleaved(cases, trials)
    expected = source[torch.from_numpy(keys)]
    for operation in cases.values():
        actual = operation()
        torch.cuda.synchronize()
        if not torch.equal(actual.cpu(), expected):
            raise RuntimeError("QSA packing changed order or tensor values")
    return {"context_tokens": context_tokens, "selected_tokens": geometry.selected_tokens,
            "selected_payload_bytes": len(keys) * geometry.bytes_per_group, "correct": True,
            "cases": {key: summarize(value, len(keys) * geometry.bytes_per_group)
                      for key, value in samples.items()},
            "storage_page_read_amplification": {str(size): read_amplification(keys, size)
                for size in (1, 4, 16, 64)},
            "sorting": sorting_benchmark(keys, trials)}
