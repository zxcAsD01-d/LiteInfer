"""Real model forward/generation correctness, without network or model downloads."""
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch


@unittest.skipUnless(find_spec("transformers"), "Install the optional hf dependency")
class HfCacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        torch.manual_seed(7)
        torch.set_num_threads(2)

    def config(self, family="qwen3"):
        from transformers import LlamaConfig, Qwen3Config
        cls = Qwen3Config if family == "qwen3" else LlamaConfig
        return cls(vocab_size=97, hidden_size=64, intermediate_size=96,
                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                   head_dim=16, max_position_embeddings=256, pad_token_id=0,
                   bos_token_id=1, eos_token_id=2)

    def cache(self, config, **kwargs):
        from liteinfer_linux.hf_cache import PagedCache
        cache = PagedCache(config, Path(self.temporary.name), disk_bytes=2**20,
                           page_tokens=4, max_tokens=128, dtype=torch.float32, **kwargs)
        self.addCleanup(cache.close)
        return cache

    def test_qwen3_and_llama_chunked_full_and_incremental_logits(self):
        from transformers import AutoModelForCausalLM
        from transformers.cache_utils import DynamicCache
        for family in ("qwen3", "llama"):
            config = self.config(family)
            model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa").eval()
            paged, baseline = self.cache(config), DynamicCache(config=config)
            with torch.inference_mode():
                for count in (3, 7, 1, 1, 5):
                    tokens = torch.randint(3, 97, (1, count))
                    expected = model(tokens, past_key_values=baseline, use_cache=True).logits
                    actual = model(tokens, past_key_values=paged, use_cache=True).logits
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertEqual(paged.get_seq_length(), 17)
            self.assertEqual(paged.store.stats()["active_pages"], 8)
            self.assertGreater(paged.store.stats()["read_bytes"], 0)

    def test_generate_greedy_matches_native_cache_and_reset_releases_pages(self):
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_config(self.config()).eval()
        cache = self.cache(model.config)
        tokens = torch.randint(3, 97, (1, 9))
        with torch.inference_mode():
            native = model.generate(tokens, max_new_tokens=8, do_sample=False)
            actual = model.generate(tokens, max_new_tokens=8, do_sample=False, past_key_values=cache)
        self.assertTrue(torch.equal(actual, native))
        cache.reset()
        self.assertEqual(cache.get_seq_length(), 0)
        self.assertEqual(cache.store.stats()["active_pages"], 0)
        with torch.inference_mode():
            model(tokens, past_key_values=cache)
        self.assertEqual(cache.get_seq_length(), 9)

    def test_failure_is_explicit_and_cache_can_be_reset(self):
        cache = self.cache(self.config())
        value = torch.ones(1, 2, 4, 16)
        with mock.patch.object(cache.store, "write", side_effect=OSError("injected write failure")):
            with self.assertRaises(OSError):
                cache.update(value, value, 0)
        self.assertTrue(cache.failed)
        with self.assertRaises(RuntimeError):
            cache.update(value, value, 0)
        cache.reset()
        cache.update(value, value, 0)
        self.assertEqual(cache.get_seq_length(), 4)

    def test_shape_grad_token_budget_and_beams_are_rejected(self):
        for value in (torch.ones(1, 2, 1, 15), torch.ones(1, 2, 129, 16),
                      torch.ones(1, 2, 1, 16, requires_grad=True)):
            cache = self.cache(self.config())
            with self.assertRaises((ValueError, MemoryError, RuntimeError)):
                cache.update(value, value, 0)
        cache = self.cache(self.config())
        with self.assertRaises(NotImplementedError):
            cache.reorder_cache(torch.tensor([0]))

    def test_unsupported_hybrid_fails_before_creating_a_swap_file(self):
        from liteinfer_linux.hf_cache import PagedCache
        config = self.config()
        config.layer_types = ["linear_attention", "full_attention"]
        with self.assertRaises(ValueError):
            PagedCache(config, Path(self.temporary.name), disk_bytes=2**20)

    def test_sessions_do_not_share_pages_or_sequence_state(self):
        a, b = self.cache(self.config()), self.cache(self.config())
        one, two = torch.ones(1, 2, 4, 16), torch.full((1, 2, 4, 16), 2.)
        a.update(one, one, 0)
        b.update(two, two, 0)
        out_a = a.update(one[..., :1, :], one[..., :1, :], 0)[0]
        out_b = b.update(two[..., :1, :], two[..., :1, :], 0)[0]
        self.assertTrue(torch.equal(out_a, torch.ones_like(out_a)))
        self.assertTrue(torch.equal(out_b, torch.full_like(out_b, 2)))
        a.close()
        self.assertEqual(b.get_seq_length(), 5)

    def test_direct_cache_and_page_exhaustion_preserve_explicit_failure(self):
        from liteinfer_linux.hf_cache import PagedCache
        value = torch.arange(128, dtype=torch.float32).reshape(1, 2, 4, 16)
        cache = self.cache(self.config(), direct=True)
        cache.update(value, value, 0)
        actual = cache.update(value[..., :1, :], value[..., :1, :], 0)[0]
        self.assertTrue(torch.equal(actual, torch.cat([value, value[..., :1, :]], dim=-2)))
        with PagedCache(self.config(), Path(self.temporary.name), disk_bytes=4096,
                        page_tokens=4, dtype=torch.float32) as limited:
            limited.update(value, value, 0)
            with self.assertRaises(MemoryError):
                limited.update(value, value, 1)
            self.assertTrue(limited.failed)
            limited.reset()
            self.assertEqual(limited.store.stats()["active_pages"], 0)
