"""Physical budget changes, family boundaries and lazy scratch ownership."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch
from transformers import AutoModelForCausalLM, Qwen3Config
from transformers.cache_utils import DynamicCache

from liteinfer_linux.cache_config import CacheScope, TieredCacheConfig
from liteinfer_linux.tiered_cache import TieredCache


class CacheBudgetTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        torch.manual_seed(71)
        torch.set_num_threads(2)
        self.config = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=96,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, max_position_embeddings=4096, pad_token_id=0, eos_token_id=2)

    def cache(self, device="cpu", gpu_bytes=0):
        limits = TieredCacheConfig(Path(self.directory.name), gpu_bytes=gpu_bytes,
            cpu_bytes=16384, io_bytes=16384, disk_bytes=2**20, workspace_bytes=2**22,
            checkpoint_bytes=65536, page_tokens=4, max_tokens=4096, io_backend="posix")
        cache = TieredCache(self.config, limits, CacheScope("budget-test"),
                           dtype=torch.float32, device=device)
        self.addCleanup(cache.close)
        return cache

    def append(self, cache, value):
        return [cache.update(value, value, layer) for layer in range(2)]

    def test_scratch_tracks_current_length_and_releases_after_failed_growth(self):
        cache = self.cache()
        value = torch.arange(128, dtype=torch.float32).view(1, 2, 4, 16)
        self.append(cache, value)
        self.assertEqual(cache.workspace.capacity, 0)
        self.append(cache, value[..., :1, :])
        self.assertEqual(cache.workspace.capacity, 8)
        self.assertEqual(cache.workspace.output.numel() * 4, 2 * 2 * 8 * 16 * 4)
        for count in (3, 1, 8, 16):
            keys = torch.ones(1, 2, count, 16)
            for output in self.append(cache, keys):
                self.assertEqual(output[0].shape[-2], cache.layers[0].length)
            self.assertLess(cache.workspace.capacity, 2 * cache.get_seq_length())
        original = torch.empty
        def fail_output(*args, **kwargs):
            if args and isinstance(args[0], int) and kwargs.get("dtype") == torch.float32:
                raise MemoryError("injected scratch failure")
            return original(*args, **kwargs)
        with mock.patch("liteinfer_linux.tiered_cache.torch.empty", side_effect=fail_output):
            with self.assertRaises(MemoryError):
                cache.workspace._grow_output(128)
        self.assertIsNone(cache.workspace.output)
        self.assertEqual(cache.stats()["workspace_bytes"], 2 * cache.store.page_bytes)
        cache.reset()
        self.assertEqual(cache.stats()["workspace_bytes"], 0)

    def test_cpu_resize_and_invalid_budgets_are_rejected(self):
        cache = self.cache()
        for value in (-1, 0, True, 1.5):
            with self.assertRaises(ValueError):
                cache.resize_gpu_budget(value)
        self.assertFalse(cache.store.failed)

    def test_parked_session_retains_kv_and_restores_scratch_on_continuation(self):
        cache = self.cache()
        value = torch.arange(128, dtype=torch.float32).view(1, 2, 4, 16)
        self.append(cache, value)
        self.append(cache, value[..., :1, :])
        cache.checkpoint("base")
        refs = tuple(cache.layers[0].pages)
        released = cache.release_workspace()
        self.assertGreater(released, 0)
        self.assertEqual(cache.workspace.capacity, 0)
        self.assertEqual(cache.stats()["workspace_bytes"], 2 * cache.store.page_bytes)
        self.assertEqual(tuple(cache.layers[0].pages), refs)
        for output in self.append(cache, value):
            expected = torch.cat((value, value[..., :1, :], value), dim=-2)
            torch.testing.assert_close(output[0], expected, rtol=0, atol=0)
        cache.rollback("base")
        self.assertEqual(cache.get_seq_length(), 5)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA validation host")
    def test_resize_releases_actual_allocation_and_preserves_fork_rollback_logits(self):
        device = "cuda"
        cache = self.cache(device, gpu_bytes=2**23)
        model = AutoModelForCausalLM.from_config(self.config, attn_implementation="sdpa").cuda().eval()
        prefix = torch.randint(3, 97, (1, 9), device=device)
        suffix = torch.randint(3, 97, (1, 1), device=device)
        with torch.inference_mode():
            model(prefix, past_key_values=cache, use_cache=True)
            cache.checkpoint("base")
            child = cache.fork()
            self.addCleanup(child.close)
            refs = tuple(cache.layers[0].pages)
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            result = cache.resize_gpu_budget(0)
            self.assertGreaterEqual(before - torch.cuda.memory_allocated(), 2**23)
            self.assertEqual(result["new_pool_bytes"], 0)
            self.assertEqual(cache.stats()["gpu_resident_pages"], 0)
            self.assertEqual(tuple(cache.layers[0].pages), refs)
            for budget in (0, 2**21, 4096, 0, 2**22):
                cache.resize_gpu_budget(budget)
                for session in (cache, child):
                    native = DynamicCache(config=self.config)
                    model(prefix, past_key_values=native, use_cache=True)
                    expected = model(suffix, past_key_values=native, use_cache=True).logits
                    actual = model(suffix, past_key_values=session, use_cache=True).logits
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    if session is cache:
                        session.rollback("base")
                    else:
                        session.crop(-1)
            self.assertGreater(cache.stats()["gpu_resizes"], 4)
            self.assertEqual(cache.stats()["family_sessions"], 2)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA validation host")
    def test_resize_checks_every_sibling_and_invalidates_page_table_generation(self):
        cache = self.cache("cuda", gpu_bytes=2**20)
        value = torch.ones(1, 2, 5, 16, device="cuda")
        self.append(cache, value)
        self.append(cache, value[..., :1, :])
        child = cache.fork()
        self.addCleanup(child.close)
        child.update(value[..., :1, :], value[..., :1, :], 0)
        before = cache.stats()
        with self.assertRaisesRegex(RuntimeError, "every live session"):
            cache.resize_gpu_budget(0)
        self.assertEqual(cache.stats()["gpu_pool_bytes"], before["gpu_pool_bytes"])
        self.assertFalse(cache.store.failed)
        child.update(value[..., :1, :], value[..., :1, :], 1)
        cache.resize_gpu_budget(4096)
        self.append(cache, value[..., :1, :])
        cache.resize_gpu_budget(2**20)
        for _ in range(2):
            self.append(cache, value[..., :1, :])
        for table in cache.workspace.tables.values():
            self.assertEqual(table.generation, cache.store.gpu_generation)
        generation = cache.store.gpu_generation
        same = cache.resize_gpu_budget(2**20 + 1)
        self.assertEqual(same["demoted_pages"], 0)
        self.assertEqual(cache.store.gpu_generation, generation)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA validation host")
    def test_resize_allocation_failure_poisoning_is_visible_to_siblings(self):
        cache = self.cache("cuda", gpu_bytes=2**20)
        value = torch.ones(1, 2, 8, 16, device="cuda")
        self.append(cache, value)
        child = cache.fork()
        self.addCleanup(child.close)
        original = torch.empty
        def fail_pool(*args, **kwargs):
            if args and isinstance(args[0], tuple) and args[0][0] > 0:
                raise torch.OutOfMemoryError("injected pool allocation failure")
            return original(*args, **kwargs)
        with mock.patch("liteinfer_linux.managed_store.torch.empty", side_effect=fail_pool):
            with self.assertRaises(torch.OutOfMemoryError):
                cache.resize_gpu_budget(2**21)
        self.assertTrue(cache.store.failed)
        self.assertEqual(cache.store.gpu.numel(), 0)
        with self.assertRaises(RuntimeError):
            child.update(value[..., :1, :], value[..., :1, :], 0)


if __name__ == "__main__":
    unittest.main()
