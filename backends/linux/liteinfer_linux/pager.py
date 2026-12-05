"""Prototype fixed-group GPU cache with a pageable CPU authoritative store."""
import numpy as np
import torch
from importlib.util import find_spec

from .common import summarize, timed
from .geometry import Geometry
from .policies import Policy, policies
from .qsa import source_tensor


class GpuPager:
    def __init__(self, source: torch.Tensor, selected: int, capacity: int, policy: Policy):
        self.source, self.policy = source, policy
        self.selected = selected
        self.stage = torch.empty((selected, source.shape[1]), dtype=source.dtype, pin_memory=True)
        self.device = torch.empty_like(self.stage, device="cuda")
        self.output = torch.empty_like(self.device)
        self.cache = torch.empty((capacity, source.shape[1]), dtype=source.dtype, device="cuda")
        self.slots: dict[int, int] = {}
        self.free = list(range(capacity - 1, -1, -1))
        self.hits = self.loaded = self.installed = 0

    @staticmethod
    def _indices(values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int64, device="cuda")

    def fetch(self, array: np.ndarray) -> torch.Tensor:
        keys = array.tolist()
        hits = [index for index, key in enumerate(keys) if key in self.slots]
        misses = [index for index, key in enumerate(keys) if key not in self.slots]
        if hits:
            slots = self._indices([self.slots[keys[index]] for index in hits])
            if not misses:
                torch.index_select(self.cache, 0, slots, out=self.output)
            else:
                self.output.index_copy_(0, self._indices(hits), self.cache.index_select(0, slots))
        if misses:
            count = len(misses)
            source_ids = torch.tensor([keys[index] for index in misses], dtype=torch.int64)
            torch.index_select(self.source, 0, source_ids, out=self.stage[:count])
            if not hits:
                self.output.copy_(self.stage[:count], non_blocking=True)
            else:
                self.device[:count].copy_(self.stage[:count], non_blocking=True)
                self.output.index_copy_(0, self._indices(misses), self.device[:count])
        self.policy.touch(keys)
        self._refresh(keys)
        self.hits += len(hits)
        self.loaded += len(misses)
        return self.output

    def _refresh(self, keys: list[int]) -> None:
        wanted = self.policy.resident()
        for key in list(self.slots):
            if key not in wanted:
                self.free.append(self.slots.pop(key))
        positions, slots = [], []
        for index, key in enumerate(keys):
            if key in wanted and key not in self.slots:
                if not self.free:
                    raise RuntimeError("Policy exceeded GPU cache capacity")
                slot = self.free.pop()
                self.slots[key] = slot
                positions.append(index)
                slots.append(slot)
        if positions:
            self.cache.index_copy_(0, self._indices(slots),
                                   self.output.index_select(0, self._indices(positions)))
        self.installed += len(positions)


def pager_benchmark(geometry: Geometry, context_tokens: int, trace: list[np.ndarray],
                    capacity: int, warmup: int = 8) -> dict[str, object]:
    source = source_tensor(context_tokens // geometry.group_tokens, geometry)
    pagers = {name: GpuPager(source, geometry.selected_groups, capacity, policy)
              for name, policy in policies(capacity).items()}
    if find_spec("triton") is not None and capacity >= geometry.selected_groups:
        from .fused import FusedGpuPager
        pagers["fused_batch_lru"] = FusedGpuPager(source, geometry.selected_groups, capacity)
    samples: dict[str, list[float]] = {name: [] for name in pagers}
    hits: dict[str, list[float]] = {name: [] for name in pagers}
    names = list(pagers)
    for step, keys in enumerate(trace):
        order = names[step % len(names):] + names[:step % len(names)]
        expected = source[torch.from_numpy(keys)]
        for name in order:
            pager = pagers[name]
            before = pager.hits
            elapsed = timed(lambda: pager.fetch(keys))
            if not torch.equal(pager.output.cpu(), expected):
                raise RuntimeError(f"GPU pager state mismatch: {name}, step {step}")
            if step >= warmup:
                samples[name].append(elapsed)
                hits[name].append((pager.hits - before) / len(keys))
    return {"correct_all_steps": True, "context_tokens": context_tokens,
            "capacity_groups": capacity, "capacity_bytes": capacity * geometry.bytes_per_group,
            "scope": "CPU policy + pack + H2D + GPU gather + cache update; no attention or model execution",
            "cases": {name: {"latency": summarize(samples[name]),
                "hit_rate": sum(hits[name]) / len(hits[name]), "hit_rate_by_step": hits[name],
                "h2d_payload_bytes_including_warmup": pager.loaded * geometry.bytes_per_group,
                "cache_install_bytes_including_warmup": pager.installed * geometry.bytes_per_group}
                for name, pager in pagers.items()}}
