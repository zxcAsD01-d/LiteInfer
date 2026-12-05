"""Deterministic synthetic QSA group IDs; never claimed as a model trace."""
import numpy as np


def access_trace(groups: int, selected: int, steps: int, seed: int,
                 locality: str = "hot_shift") -> list[np.ndarray]:
    if groups < selected * 3 or steps < 4:
        raise ValueError("Trace requires at least 3x selected groups and 4 steps")
    if locality not in ("hot_shift", "uniform"):
        raise ValueError("Unsupported locality")
    rng = np.random.default_rng(seed)
    universe = np.arange(groups, dtype=np.int64)
    result = []
    hot_size = min(groups // 3, selected * 2)
    for step in range(steps):
        if locality == "uniform":
            keys = rng.choice(universe, selected, replace=False)
        else:
            start = 0 if step < steps // 2 else groups // 2
            hot = universe[start:start + hot_size]
            cold = np.concatenate((universe[:start], universe[start + hot_size:]))
            hot_count = int(selected * .8)
            keys = np.concatenate((rng.choice(hot, hot_count, replace=False),
                                   rng.choice(cold, selected - hot_count, replace=False)))
            rng.shuffle(keys)
        result.append(np.asarray(keys, dtype=np.int64))
    return result


def bubble_order(keys: np.ndarray) -> np.ndarray:
    """Literal full adjacent-swap bubble sort, retained only as a baseline."""
    values = [(int(value), index) for index, value in enumerate(keys)]
    for end in range(len(values) - 1, 0, -1):
        changed = False
        for index in range(end):
            if values[index][0] > values[index + 1][0]:
                values[index], values[index + 1] = values[index + 1], values[index]
                changed = True
        if not changed:
            break
    return np.asarray([index for _, index in values], dtype=np.int64)


def read_amplification(keys: np.ndarray, page_groups: int) -> float:
    pages = np.unique(keys // page_groups)
    return len(pages) * page_groups / len(keys)
