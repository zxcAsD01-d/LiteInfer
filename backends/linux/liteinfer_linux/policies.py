"""Batch access policies with measured host overhead and equal cache budgets."""
from collections import OrderedDict
from collections.abc import Sequence
from typing import Protocol
import time

from .common import summarize


class Policy(Protocol):
    def resident(self) -> set[int]: ...
    def touch(self, keys: Sequence[int]) -> None: ...


class NoCache:
    def resident(self) -> set[int]:
        return set()

    def touch(self, keys: Sequence[int]) -> None:
        return None


class LRU:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.items: OrderedDict[int, None] = OrderedDict()

    def resident(self) -> set[int]:
        return set(self.items)

    def touch(self, keys: Sequence[int]) -> None:
        for key in keys:
            self.items[key] = None
            self.items.move_to_end(key)
            if len(self.items) > self.capacity:
                self.items.popitem(last=False)


class LFU:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.counts: dict[int, int] = {}
        self.accessed: dict[int, int] = {}
        self.items: set[int] = set()
        self.step = 0

    def resident(self) -> set[int]:
        return self.items.copy()

    def touch(self, keys: Sequence[int]) -> None:
        self.step += 1
        for key in keys:
            self.counts[key] = self.counts.get(key, 0) + 1
            self.accessed[key] = self.step
        candidates = self.items.union(keys)
        ranked = sorted(candidates, key=lambda key: (self.counts[key], self.accessed[key], key),
                        reverse=True)
        self.items = set(ranked[:self.capacity])


class BubbleHot:
    """Increment heat and permit only N adjacent swaps per accessed group."""
    def __init__(self, capacity: int, max_swaps: int):
        self.capacity, self.max_swaps = capacity, max_swaps
        self.order: list[int] = []
        self.positions: dict[int, int] = {}
        self.counts: dict[int, int] = {}

    def resident(self) -> set[int]:
        return set(self.order)

    def touch(self, keys: Sequence[int]) -> None:
        for key in keys:
            self.counts[key] = self.counts.get(key, 0) + 1
            if key not in self.positions:
                self.positions[key] = len(self.order)
                self.order.append(key)
            self._promote(key)
        for key in self.order[self.capacity:]:
            del self.positions[key]
        del self.order[self.capacity:]

    def _promote(self, key: int) -> None:
        position = self.positions[key]
        swaps = 0
        while position and swaps < self.max_swaps:
            previous = self.order[position - 1]
            if self.counts[previous] >= self.counts[key]:
                break
            self.order[position - 1], self.order[position] = key, previous
            self.positions[previous] = position
            position -= 1
            self.positions[key] = position
            swaps += 1


def policies(capacity: int) -> dict[str, Policy]:
    if capacity <= 0:
        raise ValueError("Cache capacity must be positive")
    return {"no_cache": NoCache(), "lru": LRU(capacity), "lfu": LFU(capacity),
            "bubble8": BubbleHot(capacity, 8), "bubble64": BubbleHot(capacity, 64)}


def simulate(trace: list, capacity: int, group_bytes: int, warmup: int = 8) -> dict[str, object]:
    report: dict[str, object] = {}
    for name, policy in policies(capacity).items():
        samples, hit_samples = [], []
        for step, array in enumerate(trace):
            keys = array.tolist()
            start = time.perf_counter_ns()
            hits = len(policy.resident().intersection(keys))
            policy.touch(keys)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if step >= warmup:
                samples.append(elapsed)
                hit_samples.append(hits / len(keys))
        report[name] = {"policy_latency": summarize(samples), "hit_rate": sum(hit_samples) / len(hit_samples),
                        "hit_rate_by_step": hit_samples, "cache_capacity_groups": capacity,
                        "cache_capacity_bytes": capacity * group_bytes}
    return report
