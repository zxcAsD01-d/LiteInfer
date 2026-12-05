"""Validate exact group identity, cache state transitions and sort permutations."""
import unittest

import numpy as np
import torch

from liteinfer_linux.geometry import Geometry
from liteinfer_linux.pager import GpuPager
from liteinfer_linux.policies import BubbleHot, LRU, policies
from liteinfer_linux.qsa import Packer, source_tensor
from liteinfer_linux.traces import access_trace, bubble_order, read_amplification


class PolicyTests(unittest.TestCase):
    def test_geometry_rejects_partial_groups_and_invalid_heads(self):
        for args in ((0, 16, 4, 64), (2, 0, 4, 64), (2, 16, 4, 63)):
            with self.assertRaises(ValueError):
                Geometry(*args)
        with self.assertRaises(ValueError):
            Geometry(2, 16, 4, 64, query_heads=3)

    def test_trace_is_unique_and_reproducible(self):
        first = access_trace(1000, 64, 16, 7)
        second = access_trace(1000, 64, 16, 7)
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(first, second)))
        self.assertTrue(all(len(np.unique(row)) == 64 for row in first))

    def test_bubble_sort_is_a_lossless_permutation(self):
        keys = np.asarray([8, 2, 7, 1, 9, 3], dtype=np.int64)
        order = bubble_order(keys)
        np.testing.assert_array_equal(keys[order], np.sort(keys))
        np.testing.assert_array_equal(keys[order][np.argsort(order)], keys)

    def test_policy_never_exceeds_budget_or_invents_keys(self):
        trace = access_trace(1000, 64, 32, 11)
        for name, policy in policies(128).items():
            seen = set()
            for row in trace:
                keys = row.tolist()
                seen.update(keys)
                policy.touch(keys)
                self.assertLessEqual(len(policy.resident()), 128, name)
                self.assertTrue(policy.resident().issubset(seen), name)

    def test_lru_replaces_old_groups(self):
        policy = LRU(2)
        policy.touch([1, 2, 1, 3])
        self.assertEqual(policy.resident(), {1, 3})

    def test_bubble_positions_remain_consistent(self):
        policy = BubbleHot(32, 8)
        for row in access_trace(1000, 64, 16, 42):
            policy.touch(row.tolist())
            self.assertEqual(policy.positions, {key: index for index, key in enumerate(policy.order)})

    def test_read_amplification_counts_unique_pages(self):
        keys = np.asarray([0, 1, 8, 9], dtype=np.int64)
        self.assertEqual(read_amplification(keys, 1), 1)
        self.assertEqual(read_amplification(keys, 4), 2)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class CudaTests(unittest.TestCase):
    def test_sorted_packing_preserves_all_values_and_original_order(self):
        geometry = Geometry(2, 16, 4, 64)
        source = source_tensor(100, geometry)
        packer = Packer(source, 16)
        keys = np.random.default_rng(9).choice(100, 16, replace=False).astype(np.int64)
        expected = source[torch.from_numpy(keys)]
        for sorter in (np.argsort, bubble_order):
            actual = packer.sorted(keys, sorter)
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(actual.cpu(), expected))

    def test_pager_matches_source_across_evictions_and_hotset_shift(self):
        geometry = Geometry(2, 16, 4, 64)
        source = source_tensor(100, geometry)
        trace = access_trace(100, 16, 16, 12)
        for name, policy in policies(24).items():
            pager = GpuPager(source, 16, 24, policy)
            for keys in trace:
                actual = pager.fetch(keys)
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(actual.cpu(), source[torch.from_numpy(keys)]), name)


if __name__ == "__main__":
    unittest.main()
