"""Online three-tier cache correctness and ownership with real model forwards."""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

import torch
from transformers import AutoModelForCausalLM, LlamaConfig, Qwen3Config
from transformers.cache_utils import DynamicCache

from liteinfer_linux.cache_config import BlockIdentity, CacheScope, TieredCacheConfig
from liteinfer_linux.managed_store import ManagedPageStore
from liteinfer_linux.tiered_cache import TieredCache


class TieredCacheTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        torch.manual_seed(29)
        torch.set_num_threads(2)

    def config(self, family="qwen3"):
        cls = Qwen3Config if family == "qwen3" else LlamaConfig
        return cls(vocab_size=97, hidden_size=64, intermediate_size=96,
                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                   head_dim=16, max_position_embeddings=256, pad_token_id=0, eos_token_id=2)

    def limits(self, **kwargs):
        base = TieredCacheConfig(Path(self.directory.name), gpu_bytes=0, cpu_bytes=3 * 4096,
                                 disk_bytes=2**20, io_bytes=3 * 4096, workspace_bytes=2**20,
                                 checkpoint_bytes=65536, page_tokens=4, max_tokens=128,
                                 io_backend="posix")
        return replace(base, **kwargs)

    def cache(self, config=None, device="cpu", **kwargs):
        cache = TieredCache(config or self.config(), self.limits(**kwargs), CacheScope("test-revision"),
                            dtype=torch.float32, device=device)
        self.addCleanup(cache.close)
        return cache

    def forward(self, model, tokens, cache):
        with torch.inference_mode():
            return model(tokens, past_key_values=cache, use_cache=True).logits

    def continuation(self, model, chunks, suffix, cache):
        native = DynamicCache(config=model.config)
        for chunk in chunks:
            if chunk.shape[-1]:
                self.forward(model, chunk, native)
        expected = self.forward(model, suffix, native)
        actual = self.forward(model, suffix, cache)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_cpu_warm_append_avoids_write_until_pressure_and_identity_isolation(self):
        cache = self.cache(cpu_bytes=65536)
        value = torch.arange(128, dtype=torch.float32).view(1, 2, 4, 16)
        for layer in range(2):
            cache.update(value, value, layer)
        self.assertEqual(cache.stats()["written_bytes"], 0)
        ref = cache.layers[0].pages[0]
        identity = cache.store._pages[ref].identity
        self.assertEqual(cache.store.lookup(identity), ref)
        with self.assertRaises(KeyError):
            cache.store.lookup(replace(identity, scope=CacheScope("another-revision").fingerprint()))
        cache.reset()
        with self.assertRaises(KeyError):
            cache.store.retain(ref)
        for layer in range(2):
            cache.update(value, value, layer)
        self.assertNotEqual(ref, cache.layers[0].pages[0])

    def test_qwen3_llama_chunked_and_incremental_logits_with_cpu_ssd_eviction(self):
        for family in ("qwen3", "llama"):
            config = self.config(family)
            model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa").eval()
            cache, native = self.cache(config), DynamicCache(config=config)
            for count in (3, 7, 1, 1, 5):
                tokens = torch.randint(3, 97, (1, count))
                expected = self.forward(model, tokens, native)
                actual = self.forward(model, tokens, cache)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertGreater(cache.stats()["written_bytes"], 0)
            self.assertGreater(cache.stats()["read_bytes"], 0)
            self.assertLessEqual(cache.stats()["cpu_pool_bytes"], cache.store.config.cpu_bytes)
            self.assertLessEqual(cache.stats()["io_pool_bytes"], cache.store.config.io_bytes)

    def test_generate_fork_rollback_crop_and_parent_close(self):
        config = self.config()
        model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa").eval()
        cache = self.cache()
        prefix, a, b, suffix = [torch.randint(3, 97, (1, n)) for n in (9, 7, 5, 1)]
        self.forward(model, prefix, cache)
        cache.checkpoint("base")
        child = cache.fork()
        self.addCleanup(child.close)
        self.assertGreater(cache.stats()["reference_saved_bytes"], 0)
        self.continuation(model, [prefix], a, cache)
        cache.checkpoint("a")
        cache.rollback("base")
        self.continuation(model, [prefix], b, cache)
        cache.rollback("a")
        self.continuation(model, [prefix, a], suffix, cache)
        cropped = DynamicCache(config=config)
        for chunk in (prefix, a, suffix):
            self.forward(model, chunk, cropped)
        cropped.crop(-11)
        cache.crop(-11)
        expected = self.forward(model, suffix, cropped)
        actual = self.forward(model, suffix, cache)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        cache.close()
        self.continuation(model, [prefix], b, child)
        self.assertEqual(child.stats()["family_sessions"], 1)
        child.reset()
        self.assertEqual(child.stats()["page_references"], 0)
        with torch.inference_mode():
            expected = model.generate(prefix, max_new_tokens=4, do_sample=False)
            actual = model.generate(prefix, max_new_tokens=4, do_sample=False, past_key_values=child)
        self.assertTrue(torch.equal(expected, actual))

    def test_budgets_failed_operations_and_snapshot_boundary(self):
        cache = self.cache(max_branches=1, max_checkpoints=1, checkpoint_bytes=8192)
        value = torch.ones(1, 2, 5, 16)
        cache.update(value, value, 0)
        with self.assertRaises(RuntimeError):
            cache.fork()
        cache.update(value, value, 1)
        cache.checkpoint("one")
        with self.assertRaises(MemoryError):
            cache.checkpoint("two")
        with self.assertRaises(MemoryError):
            cache.fork()
        self.assertEqual(cache.stats()["family_sessions"], 1)
        self.assertEqual(cache.stats()["checkpoint_bytes"], 8192)
        with self.assertRaises(KeyError):
            cache.rollback("missing")
        with self.assertRaises(ValueError):
            cache.crop(1)
        cache.reset()
        self.assertEqual(cache.stats()["workspace_bytes"], 0)
        self.assertEqual(cache.stats()["checkpoint_bytes"], 0)
        small = self.cache(workspace_bytes=4096)
        small.update(value[..., :1, :], value[..., :1, :], 0)
        with self.assertRaises(MemoryError):
            small.update(value[..., :1, :], value[..., :1, :], 0)
        self.assertTrue(small.failed)

    def test_checkpoint_failure_unwinds_references_and_memory(self):
        cache = self.cache(cpu_bytes=65536)
        value = torch.ones(1, 2, 5, 16)
        for layer in range(2):
            cache.update(value, value, layer)
        before = cache.stats()
        with mock.patch.object(cache, "_synchronize", side_effect=RuntimeError("injected fence failure")):
            with self.assertRaises(RuntimeError):
                cache.checkpoint("failed")
        self.assertEqual(cache.stats()["page_references"], before["page_references"])
        self.assertEqual(cache.stats()["checkpoint_bytes"], before["checkpoint_bytes"])
        self.assertEqual(cache.stats()["checkpoints"], 0)

    def test_corruption_and_write_failure_are_visible_without_slot_reuse(self):
        cache = self.cache()
        value = torch.ones(1, 2, 8, 16)
        for layer in range(2):
            cache.update(value, value, layer)
        cache.store.flush()
        page = cache.store._pages[cache.layers[0].pages[0]]
        os.pwrite(cache.store._io._file.fileno(), b"corrupt", page.disk[0] * cache.store.page_bytes)
        for ref, entry in cache.store._pages.items():
            if entry.io is not None:
                cache.store._recycle_io(set(cache.store._pages) - {ref})
        with self.assertRaises(OSError):
            cache.update(value[..., :1, :], value[..., :1, :], 0)
        self.assertTrue(cache.failed)
        other = self.cache()
        with mock.patch.object(other.store._io, "_transfer", side_effect=OSError("injected SSD failure")):
            other.update(value, value, 0)
            with self.assertRaises(OSError):
                other.store.flush()
            self.assertTrue(other.store.failed)
            # Keep the fault active until the remaining queued write finishes.
            with self.assertRaises(ExceptionGroup):
                other.close()

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA validation host")
    def test_cuda_hot_mixed_ssd_direct_fork_and_rollback_bitwise_logits(self):
        config = self.config()
        model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa").cuda().eval()
        for budget, direct in ((128 * 4096, False), (3 * 4096, False), (3 * 4096, True), (0, False)):
            cache = self.cache(config, device="cuda", gpu_bytes=budget, direct=direct)
            chunks = [torch.randint(3, 97, (1, n), device="cuda") for n in (9, 7, 1)]
            native = DynamicCache(config=config)
            for tokens in chunks[:2]:
                expected = self.forward(model, tokens, native)
                actual = self.forward(model, tokens, cache)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            cache.checkpoint("base")
            child = cache.fork()
            self.addCleanup(child.close)
            self.continuation(model, chunks[:2], chunks[2], child)
            self.continuation(model, chunks[:2], chunks[2], cache)
            cache.rollback("base")
            cache.crop(-10)
            cropped = DynamicCache(config=config)
            for tokens in chunks[:2]:
                self.forward(model, tokens, cropped)
            cropped.crop(-10)
            expected = self.forward(model, chunks[2], cropped)
            actual = self.forward(model, chunks[2], cache)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            cache.close()
            self.continuation(model, chunks[:2] + [chunks[2]], chunks[2], child)
            if budget > 100 * 4096:
                self.assertEqual(child.stats()["written_bytes"], 0)
            else:
                self.assertGreater(child.stats()["written_bytes"], 0)
            child.close()

    def test_pending_write_quarantines_logical_and_physical_slots(self):
        store = ManagedPageStore(self.limits(cpu_bytes=5 * 4096), 4096, torch.device("cpu"))
        self.addCleanup(store.close)
        source = torch.arange(4096, dtype=torch.int32).to(torch.uint8)
        identity = BlockIdentity("scope", "sequence", 0, 0, 4, "uint8", (4096,))
        ref = store.put(identity, source)
        entered, proceed = threading.Event(), threading.Event()
        transfer = store._io._transfer
        def delayed(*args):
            entered.set()
            if not proceed.wait(5):
                raise TimeoutError("Test did not release the write")
            return transfer(*args)
        with mock.patch.object(store._io, "_transfer", side_effect=delayed):
            store._spill([(ref, store._pages[ref])])
            self.assertTrue(entered.wait(5))
            old_disk = store._pages[ref].disk
            self.assertEqual(store.describe(ref)["state"], "write_pending")
            store.release(ref)
            try:
                self.assertEqual(store.describe(ref)["state"], "retired")
                replacement = store.put(replace(identity, sequence="new"), source)
                self.assertNotEqual(replacement.slot, ref.slot)
                self.assertNotIn(old_disk[0], store._disk_free)
                self.assertEqual(store.stats()["retired_pages"], 1)
            finally:
                proceed.set()
            store.drain()
        self.assertEqual(store.stats()["retired_pages"], 0)
        current = store.put(replace(identity, sequence="reuse"), source)
        self.assertEqual(current.slot, ref.slot)
        self.assertNotEqual(current.generation, ref.generation)
        with self.assertRaises(KeyError):
            store.retain(ref)
        store.release(replacement)
        store.release(current)
        self.assertEqual(store.stats()["active_pages"], 0)

    def test_index_limit_scope_errors_and_hybrid_rejection(self):
        store = ManagedPageStore(self.limits(max_pages=1), 4096, torch.device("cpu"))
        self.addCleanup(store.close)
        source = torch.zeros(4096, dtype=torch.uint8)
        identity = BlockIdentity("scope", "sequence", 0, 0, 4, "uint8", (4096,))
        ref = store.put(identity, source)
        with self.assertRaises(MemoryError):
            store.put(replace(identity, sequence="second"), source)
        store.release(ref)
        for _ in range(1000):
            ref = store.put(identity, source)
            store.retain(ref)
            store.release(ref)
            store.release(ref)
        self.assertEqual(len(store._generations), 1)
        config = self.config()
        config.layer_types = ["linear_attention", "full_attention"]
        with self.assertRaises(ValueError):
            self.cache(config)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA validation host")
    def test_fused_decode_preserves_strided_batched_kv_and_page_boundaries(self):
        for dtype in (torch.float32, torch.bfloat16):
            for budget in (0, 128 * 4096):
                cache = TieredCache(self.config(), self.limits(gpu_bytes=budget),
                                    CacheScope("fused-test"), dtype=dtype, batch_size=2, device="cuda")
                self.addCleanup(cache.close)
                histories = [None, None]
                for count in (1, 1, 1, 1, 3, 1, 1, 1, 5, 1, 1):
                    keys = torch.randn(2, 2, count, 32, device="cuda", dtype=dtype)[..., ::2]
                    values = torch.randn(2, count, 2, 16, device="cuda", dtype=dtype).transpose(1, 2)
                    for layer in range(2):
                        previous = histories[layer]
                        expected = (keys, values) if previous is None else tuple(
                            torch.cat((old, new), dim=-2) for old, new in zip(previous, (keys, values)))
                        actual = cache.update(keys, values, layer)
                        for value, reference in zip(actual, expected):
                            torch.testing.assert_close(value, reference, rtol=0, atol=0)
                        histories[layer] = expected
                cache.checkpoint("complete")
                child = cache.fork()
                self.addCleanup(child.close)
                for layer in range(2):
                    actual = child.update(keys[..., :1, :], values[..., :1, :], layer)
                    for value, previous, added in zip(actual, histories[layer], (keys, values)):
                        expected = torch.cat((previous, added[..., :1, :]), dim=-2)
                        torch.testing.assert_close(value, expected, rtol=0, atol=0)
                child.close()
                cache.rollback("complete")
                cache.close()

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA validation host")
    def test_page_tables_reuse_invalidate_and_release_their_budget(self):
        cache = self.cache(device="cuda", gpu_bytes=128 * 4096)
        value = torch.ones(1, 2, 5, 16, device="cuda")
        for layer in range(2):
            cache.update(value, value, layer)
        for _ in range(2):
            for layer in range(2):
                cache.update(value[..., :1, :], value[..., :1, :], layer)
        self.assertEqual(cache.stats()["page_table_uploads"], 2)
        self.assertEqual(cache.stats()["page_table_hits"], 2)
        cache.checkpoint("seven")
        for layer in range(2):
            cache.update(value[..., :1, :], value[..., :1, :], layer)
        self.assertEqual(cache.stats()["page_table_uploads"], 4)
        cache.rollback("seven")
        for layer in range(2):
            cache.update(value[..., :2, :], value[..., :2, :], layer)
            refs = cache.layers[layer].pages
            expected = torch.tensor([(cache.store._pages[ref].gpu, i) for i, ref in enumerate(refs)]).T
            actual = cache.workspace.tables[layer].device[:, :len(refs)].cpu()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(cache.stats()["page_table_uploads"] + cache.stats()["page_table_hits"], 8)
        cache.reset()
        self.assertEqual(cache.stats()["workspace_bytes"], 0)
        self.assertEqual(cache.workspace.tables, {})

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA validation host")
    def test_hot_admission_heap_is_bounded_and_sibling_cuda_streams_are_safe(self):
        limits = self.limits(gpu_bytes=4 * 4096, cpu_bytes=5 * 4096)
        store = ManagedPageStore(limits, 4096, torch.device("cuda:0"))
        self.addCleanup(store.close)
        source = torch.arange(4096, dtype=torch.int32, device="cuda").to(torch.uint8)
        identity = BlockIdentity("scope", "sequence", 0, 0, 4, "uint8", (4096,))
        refs = [store.put(replace(identity, sequence=str(i)), source) for i in range(6)]
        cold = refs[0]
        self.assertIsNone(store._pages[cold].gpu)
        for _ in range(20):
            store.gpu_slot(cold)
        store.promote(cold, store.host_page(cold).to("cuda"), set())
        self.assertIsNotNone(store._pages[cold].gpu)
        self.assertTrue(torch.equal(store.gpu[store.gpu_slot(cold)], source))
        for _ in range(1000):
            store.gpu_slot(cold)
        self.assertLessEqual(len(store._gpu_heap), 4 * len(store.gpu))
        config = self.config()
        model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa").cuda().eval()
        cache = self.cache(config, device="cuda", gpu_bytes=32 * 4096)
        prefix = torch.randint(3, 97, (1, 9), device="cuda")
        suffix = torch.randint(3, 97, (1, 1), device="cuda")
        self.forward(model, prefix, cache)
        child = cache.fork()
        self.addCleanup(child.close)
        with torch.cuda.stream(torch.cuda.Stream()):
            self.continuation(model, [prefix], suffix, child)
        self.continuation(model, [prefix], suffix, cache)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA validation host")
    def test_batched_access_and_lazy_heap_match_current_eviction_priorities(self):
        source = torch.ones(4096, dtype=torch.uint8, device="cuda")
        identity = BlockIdentity("scope", "sequence", 0, 0, 4, "uint8", (4096,))
        for policy in ("lru", "reuse"):
            store = ManagedPageStore(self.limits(gpu_bytes=16 * 4096, policy=policy),
                                     4096, torch.device("cuda:0"))
            self.addCleanup(store.close)
            refs = [store.put(replace(identity, sequence=str(i)), source) for i in range(8)]
            initial_heap = len(store._gpu_heap)
            for step in range(40):
                accessed = refs[step % len(refs):]
                before = store.stats()
                hot, cold = store.gpu_slots(accessed)
                self.assertEqual(hot, [(store._pages[ref].gpu, i) for i, ref in enumerate(accessed)])
                self.assertEqual(cold, [])
                self.assertEqual(store.stats()["reads"] - before["reads"], len(accessed))
                self.assertEqual(store.stats()["gpu_hits"] - before["gpu_hits"], len(accessed))
            self.assertEqual(len(store._gpu_heap), initial_heap)
            store.retain(refs[0])
            store.retain(refs[1])
            store.release(refs[1])
            protected = {refs[2]}
            expected = min((r for r in refs if r not in protected),
                           key=lambda r: (store._gpu_key(store._pages[r]), store._pages[r].touched, r.slot))
            self.assertEqual(store._gpu_victim(protected)[0], expected)
            with self.assertRaises(MemoryError):
                store._gpu_victim(set(refs))
            self.assertLessEqual(len(store._gpu_heap), 4 * len(refs))
            store.release(refs[0])
            store.release(refs[-1])
            with self.assertRaises(KeyError):
                store.gpu_slots([refs[-1]])

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA validation host")
    def test_dense_scan_does_not_repromote_the_entire_history_each_step(self):
        limits = self.limits(gpu_bytes=16 * 4096, cpu_bytes=2**21, max_pages=512)
        store = ManagedPageStore(limits, 4096, torch.device("cuda:0"))
        self.addCleanup(store.close)
        source = torch.ones(4096, dtype=torch.uint8, device="cuda")
        identity = BlockIdentity("scope", "sequence", 0, 0, 4, "uint8", (4096,))
        refs = [store.put(replace(identity, sequence=str(i)), source) for i in range(400)]
        for step in range(8):
            if step == 3:
                initial = store.stats()["gpu_promotions"]
            for ref in refs:
                if store.gpu_slot(ref) is None:
                    store.promote(ref, source, set())
        promotions = store.stats()["gpu_promotions"] - initial
        self.assertLess(promotions, len(refs))

    def test_demand_read_waits_past_unrelated_completion_with_full_staging(self):
        store = ManagedPageStore(self.limits(cpu_bytes=8 * 4096, io_bytes=8192),
                                 4096, torch.device("cpu"))
        self.addCleanup(store.close)
        source = torch.ones(4096, dtype=torch.uint8)
        identity = BlockIdentity("scope", "sequence", 0, 0, 4, "uint8", (4096,))
        a = store.put(identity, source)
        b = store.put(replace(identity, sequence="b"), source * 2)
        store.flush()
        c = store.put(replace(identity, sequence="c"), source * 3)
        write_started, read_started, write_waiting = threading.Event(), threading.Event(), threading.Event()
        write_allowed, read_allowed, recycled = threading.Event(), threading.Event(), threading.Event()
        transfer, recycle, poll = store._io._transfer, store._recycle_io, store._io.poll
        write_future = None
        first_read = True
        def delayed(offsets, buffers, write):
            nonlocal first_read
            gate = None
            if write:
                write_started.set()
                gate = write_allowed
            elif first_read:
                first_read = False
                read_started.set()
                gate = read_allowed
            if gate is not None and not gate.wait(5):
                raise TimeoutError("Test did not release the I/O request")
            return transfer(offsets, buffers, write)
        def observe(exclude):
            recycle(exclude)
            recycled.set()
        def observe_poll(future, wait=False):
            if future is write_future and wait:
                write_waiting.set()
            return poll(future, wait)
        with mock.patch.object(store._io, "_transfer", side_effect=delayed), \
                mock.patch.object(store, "_recycle_io", side_effect=observe), \
                mock.patch.object(store._io, "poll", side_effect=observe_poll):
            store._spill([(c, store._pages[c])])
            write_future = store._pages[c].pending
            self.assertTrue(write_started.wait(5))
            store.prefetch([a])
            with ThreadPoolExecutor(1) as pool:
                future = pool.submit(store.host_page, b)
                try:
                    self.assertTrue(write_waiting.wait(5))
                    write_allowed.set()
                    self.assertTrue(read_started.wait(5))
                    self.assertTrue(recycled.wait(5))
                finally:
                    write_allowed.set()
                    read_allowed.set()
                self.assertTrue(torch.equal(future.result(timeout=5), source * 2))
