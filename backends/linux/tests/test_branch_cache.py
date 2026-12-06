"""Fork/rollback identity, bounded ownership, lossless model continuation and I/O."""
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch
HAS_HF = find_spec("transformers") is not None
if HAS_HF:
    from transformers import AutoModelForCausalLM, LlamaConfig, Qwen3Config
    from transformers.cache_utils import DynamicCache
    from liteinfer_linux.branch_cache import BranchingCache


@unittest.skipUnless(HAS_HF, "Install the optional hf dependency")
class BranchCacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        torch.manual_seed(17)
        torch.set_num_threads(2)

    def config(self, family="qwen3"):
        cls = Qwen3Config if family == "qwen3" else LlamaConfig
        return cls(vocab_size=97, hidden_size=64, intermediate_size=96,
                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                   head_dim=16, max_position_embeddings=256)

    def cache(self, config=None, **kwargs):
        cache = BranchingCache(config or self.config(), Path(self.temporary.name),
                               disk_bytes=2**20, page_tokens=4, max_tokens=128,
                               dtype=torch.float32, **kwargs)
        self.addCleanup(cache.close)
        return cache

    def forward(self, model, tokens, cache=None):
        with torch.inference_mode():
            return model(tokens, past_key_values=cache, use_cache=True).logits

    def assert_continuation(self, model, prefix, suffix, cache):
        native = DynamicCache(config=model.config)
        chunks = prefix if isinstance(prefix, list) else [prefix]
        for chunk in chunks:
            if chunk.shape[-1]:
                self.forward(model, chunk, native)
        expected = self.forward(model, suffix, native)
        actual = self.forward(model, suffix, cache)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_forks_share_only_full_pages_and_survive_parent_close(self):
        cache = self.cache()
        value = torch.arange(288, dtype=torch.float32).reshape(1, 2, 9, 16)
        for layer in range(2):
            cache.update(value, value, layer)
        before = cache.stats()
        child = cache.fork()
        self.addCleanup(child.close)
        self.assertEqual(child.stats()["active_pages"], before["active_pages"])
        self.assertEqual(child.stats()["written_bytes"], before["written_bytes"])
        self.assertEqual(child.stats()["shared_pages"], 4)
        self.assertNotEqual(cache.layers[0].raw.data_ptr(), child.layers[0].raw.data_ptr())
        cache.close()
        actual = child.update(value[..., :1, :], value[..., :1, :], 0)[0]
        self.assertTrue(torch.equal(actual, torch.cat([value, value[..., :1, :]], dim=-2)))
        child.close()
        self.assertTrue(child.store._file.closed)

    def test_qwen3_and_llama_divergent_forks_match_fresh_context(self):
        for family in ("qwen3", "llama"):
            model = AutoModelForCausalLM.from_config(self.config(family), attn_implementation="sdpa").eval()
            cache = self.cache(model.config)
            prefix, a, b = [torch.randint(3, 97, (1, n)) for n in (9, 7, 5)]
            self.forward(model, prefix, cache)
            child = cache.fork()
            self.addCleanup(child.close)
            self.assert_continuation(model, prefix, a, cache)
            self.assert_continuation(model, prefix, b, child)
            self.assertNotEqual(cache.layers[0].pages[-1], child.layers[0].pages[-1])

    def test_checkpoint_rollback_revisit_and_fork_checkpoint(self):
        model = AutoModelForCausalLM.from_config(self.config(), attn_implementation="sdpa").eval()
        cache = self.cache()
        prefix, a, b, suffix = [torch.randint(3, 97, (1, n)) for n in (9, 7, 5, 1)]
        self.forward(model, prefix, cache)
        cache.checkpoint("base")
        self.forward(model, a, cache)
        cache.checkpoint("branch-a")
        before = cache.stats()
        self.assertEqual(cache.rollback("base"), 9)
        self.assertEqual(cache.stats()["read_bytes"], before["read_bytes"])
        self.assertEqual(cache.stats()["written_bytes"], before["written_bytes"])
        self.assert_continuation(model, prefix, b, cache)
        cache.rollback("branch-a")
        self.assert_continuation(model, [prefix, a], suffix, cache)
        child = cache.fork("base")
        self.addCleanup(child.close)
        self.assert_continuation(model, prefix, b, child)
        self.assertEqual(cache.stats()["rollback_hits"], 2)

    def test_crop_removes_count_and_partial_disk_page_is_lossless(self):
        model = AutoModelForCausalLM.from_config(self.config(), attn_implementation="sdpa").eval()
        cache = self.cache(direct=True)
        prefix, suffix = [torch.randint(3, 97, (1, n)) for n in (17, 3)]
        self.forward(model, prefix, cache)
        cache.checkpoint("long")
        native = DynamicCache(config=model.config)
        self.forward(model, prefix, native)
        native.crop(-11)
        cache.crop(-11)
        self.assertEqual(cache.get_seq_length(), 6)
        expected = self.forward(model, suffix, native)
        actual = self.forward(model, suffix, cache)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        cache.rollback("long")
        self.assert_continuation(model, prefix, suffix, cache)
        cache.crop(-1000)
        self.assertEqual(cache.get_seq_length(), 0)
        self.assert_continuation(model, prefix[:, :0], suffix, cache)

    def test_budgets_missing_and_released_checkpoints(self):
        cache = self.cache(max_branches=2, max_checkpoints=1, checkpoint_bytes=8192)
        value = torch.ones(1, 2, 5, 16)
        for layer in range(2):
            cache.update(value, value, layer)
        cache.checkpoint("one")
        with self.assertRaises(MemoryError):
            cache.checkpoint("two")
        with self.assertRaises(ValueError):
            cache.checkpoint("one")
        with self.assertRaises(KeyError):
            cache.rollback("missing")
        child = cache.fork()
        self.addCleanup(child.close)
        with self.assertRaises(MemoryError):
            cache.fork()
        self.assertEqual(cache.store.sessions, 2)
        child.close()
        cache.release_checkpoint("one")
        with self.assertRaises(KeyError):
            cache.rollback("one")
        with self.assertRaises(ValueError):
            cache.crop(1)
        cache.reset()
        self.assertEqual(cache.stats()["active_pages"], 0)
        small = self.cache(checkpoint_bytes=0)
        for layer in range(2):
            small.update(value, value, layer)
        with self.assertRaises(MemoryError):
            small.checkpoint("too-large")

    def test_forward_boundary_failure_and_reset_are_explicit(self):
        cache = self.cache()
        value = torch.ones(1, 2, 4, 16)
        cache.update(value, value, 0)
        with self.assertRaises(RuntimeError):
            cache.fork()
        cache.update(value, value, 1)
        cache.checkpoint("before")
        with mock.patch.object(cache.store, "read_many_into", side_effect=OSError("injected read failure")):
            with self.assertRaises(OSError):
                cache.update(value[..., :1, :], value[..., :1, :], 0)
        with self.assertRaises(RuntimeError):
            cache.rollback("before")
        cache.reset()
        self.assertEqual(cache.stats()["page_references"], 0)
        self.assertEqual(cache.stats()["checkpoints"], 0)

    def test_discarded_branch_slots_never_match_stale_kv(self):
        cache = self.cache()
        prefix, old, new = [torch.full((1, 2, 8, 16), value) for value in (1., 2., 3.)]
        for layer in range(2):
            cache.update(prefix, prefix, layer)
        cache.checkpoint("root")
        for layer in range(2):
            cache.update(old, old, layer)
        abandoned = cache.layers[0].pages[2:]
        cache.rollback("root")
        for ref in abandoned:
            with self.assertRaises(KeyError):
                cache.store.heat(ref)
        for layer in range(2):
            actual = cache.update(new, new, layer)[0]
            self.assertTrue(torch.equal(actual, torch.cat([prefix, new], dim=-2)))
        self.assertFalse(set(abandoned) & set(cache.layers[0].pages))

    def test_parallel_sibling_lifecycle_does_not_leak_references(self):
        cache = self.cache()
        value = torch.ones(1, 2, 9, 16)
        for layer in range(2):
            cache.update(value, value, layer)
        # Fork is a parent operation and must not race another operation on that parent.
        children = [cache.fork() for _ in range(4)]
        def use_child(item):
            index, child = item
            with child:
                changed = torch.full((1, 2, 7, 16), float(index))
                for layer in range(2):
                    child.update(changed, changed, layer)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(use_child, enumerate(children)))
        self.assertEqual(cache.stats()["page_references"], 4)
        self.assertEqual(cache.stats()["active_pages"], 4)
        self.assertEqual(cache.stats()["family_sessions"], 1)
