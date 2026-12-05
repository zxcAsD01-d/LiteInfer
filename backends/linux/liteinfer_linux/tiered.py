"""Read-only SSD -> bounded CPU LRU -> bounded GPU LRU KV placement."""
import numpy as np
import torch

from .fused import FusedGpuPager
from .geometry import Geometry
from .storage import NativeStore


class TieredKvPager(FusedGpuPager):
    """Dense ordinals address an immutable, caller-owned full-key manifest."""
    def __init__(self, store: NativeStore, manifest: np.ndarray, geometry: Geometry, capacity: int):
        if manifest.ndim != 1 or manifest.dtype != np.uint64 or not len(manifest):
            raise ValueError("Expected a nonempty uint64 manifest")
        if store.block_bytes != geometry.bytes_per_group or geometry.dtype_bytes != 2:
            raise ValueError("Store geometry must match BF16 KV blocks")
        # Reject a manifest permutation that would change ordinal identity.
        if not np.array_equal(store.lookup(manifest), np.arange(len(manifest), dtype=np.uint64)):
            raise ValueError("Manifest must match physical file order")
        self.store, self.manifest = store, manifest.copy()
        self.io_totals = {"hits": 0, "read_calls": 0, "read_bytes": 0, "submission_calls": 0}
        descriptor = torch.empty((len(manifest), geometry.elements_per_group),
                                 dtype=torch.bfloat16, device="meta")
        super().__init__(descriptor, geometry.selected_groups, capacity, self._load_blocks)

    def _load_blocks(self, ordinals: np.ndarray, target: torch.Tensor) -> None:
        stats = self.store.fetch(self.manifest[ordinals], target.view(torch.uint8).numpy())
        for name, value in stats.items():
            self.io_totals[name] += value
