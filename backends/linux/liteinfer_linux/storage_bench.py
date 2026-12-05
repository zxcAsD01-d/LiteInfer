"""Native hash/I/O and two-slot overlap benchmarks with real SDPA kernels."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as functional

from .common import summarize, timed
from .geometry import Geometry
from .storage import NativeStore
from .traces import access_trace


def pinned_bytes(count: int) -> torch.Tensor:
    allocation = torch.empty(count + 4096, dtype=torch.uint8, pin_memory=True)
    offset = (-allocation.data_ptr()) % 4096
    return allocation[offset:offset + count]


def session_trace(groups: int, selected: int, sessions: int, steps: int,
                  seed: int, contiguous: bool = False) -> list[np.ndarray]:
    traces = [access_trace(groups, selected, steps, seed + session) for session in range(sessions)]
    rng = np.random.default_rng(seed)
    jobs = []
    for step in range(steps):
        for session in range(sessions):
            keys = traces[session][step]
            if contiguous:
                start = int(rng.integers(groups - selected + 1))
                keys = rng.permutation(np.arange(start, start + selected))
            jobs.append(keys.astype(np.uint64) | np.uint64(session << 32))
    return jobs


def expected_rows(keys: np.ndarray, groups: int) -> torch.Tensor:
    ordinals = (keys >> np.uint64(32)) * np.uint64(groups) + (keys & np.uint64(0xffffffff))
    return torch.from_numpy(ordinals.astype(np.int64))


def index_benchmark(lib, path: Path, keys: np.ndarray, block: int,
                    trace: list[np.ndarray], trials: int) -> dict[str, object]:
    mapping = {int(key): index for index, key in enumerate(keys)}
    samples = {"python_dict": [], "native_hash_validated": []}
    with NativeStore(lib, path, keys, block) as store:
        for step in range(trials + 4):
            request = trace[step % len(trace)]
            functions = {"python_dict": lambda: np.fromiter(
                (mapping[int(key)] for key in request), dtype=np.uint64, count=len(request)),
                "native_hash_validated": lambda: store.lookup(request)}
            for name in list(functions)[::1 if step % 2 else -1]:
                elapsed = timed(functions[name], cuda=False)
                if step >= 4:
                    samples[name].append(elapsed)
            np.testing.assert_array_equal(functions["python_dict"](), store.lookup(request))
    return {"correct": True, "entries": len(keys), "batch_groups": len(trace[0]),
            "scope": "Resident lookup only; native includes duplicate validation and FFI",
            "cases": {name: summarize(values) for name, values in samples.items()}}


def io_benchmark(lib, path: Path, keys: np.ndarray, source: torch.Tensor, geometry: Geometry,
                 groups: int, trace: list[np.ndarray], capacity: int) -> dict[str, object]:
    from contextlib import ExitStack
    settings = {"buffered_single": (False, False, 0, False),
                "buffered_merged": (False, True, 0, False),
                "direct_single": (True, False, 0, False),
                "direct_merged": (True, True, 0, False),
                "direct_resident_lru": (True, True, capacity, False)}
    if lib.li_uring_compiled() and lib.li_uring_probe() == 0:
        settings["direct_uring"] = (True, True, 0, True)
        settings["direct_uring_resident"] = (True, True, capacity, True)
    stage = pinned_bytes(len(trace[0]) * geometry.bytes_per_group)
    gpu = torch.empty_like(stage, device="cuda")
    samples = {name: [] for name in settings}
    statistics = {name: [] for name in settings}
    cpu = {name: [] for name in settings}
    with ExitStack() as stack:
        stores = {name: stack.enter_context(NativeStore(lib, path, keys, geometry.bytes_per_group,
                  budget, direct, merge, uring))
                  for name, (direct, merge, budget, uring) in settings.items()}
        names = list(stores)
        for step, request in enumerate(trace):
            expected = source[expected_rows(request, groups)].view(torch.uint8).flatten()
            for name in names[step % len(names):] + names[:step % len(names)]:
                def operation():
                    stats = stores[name].fetch(request, stage.numpy())
                    gpu.copy_(stage, non_blocking=True)
                    return stats
                torch.cuda.synchronize()
                start, process = time.perf_counter_ns(), time.process_time_ns()
                stats = operation()
                torch.cuda.synchronize()
                elapsed = (time.perf_counter_ns() - start) / 1e6
                process_ms = (time.process_time_ns() - process) / 1e6
                if not torch.equal(gpu.cpu(), expected):
                    raise RuntimeError(f"Storage placement mismatch: {name}, step {step}")
                if step >= 8:
                    samples[name].append(elapsed)
                    statistics[name].append(stats)
                    cpu[name].append(process_ms)
    return _io_report(samples, statistics, cpu, stage.numel(), len(trace[0]), capacity)


def _io_report(samples, statistics, cpu, payload: int, selected: int, capacity: int):
    cases = {}
    for name, values in samples.items():
        stats = statistics[name]
        cases[name] = {"placement": summarize(values, payload),
                       "cpu_time": summarize(cpu[name]),
                       "resident_hit_rate": sum(row["hits"] for row in stats) / (len(stats) * selected),
                       "read_calls": sum(row["read_calls"] for row in stats),
                       "submission_calls": sum(row["submission_calls"] for row in stats),
                       "read_bytes": sum(row["read_bytes"] for row in stats),
                       "per_step": stats}
    return {"correct_all_transfers": True, "resident_capacity_groups": capacity,
            "scope": "hash + bounded CPU LRU + preadv + pinned H2D + completion; no attention",
            "cache_state": "buffered is warm guest page cache; direct bypasses guest page cache only",
            "cases": cases}


class AttentionWork:
    def __init__(self, geometry: Geometry, repeats: int):
        self.geometry, self.repeats = geometry, repeats
        self.query = torch.ones((1, geometry.query_heads or geometry.kv_heads, 1, geometry.head_dim),
                                dtype=torch.bfloat16, device="cuda") / 16

    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        g = self.geometry
        packed = data.view(torch.bfloat16).reshape(-1, 2, g.group_tokens, g.kv_heads, g.head_dim)
        key = packed[:, 0].reshape(-1, g.kv_heads, g.head_dim).transpose(0, 1).unsqueeze(0)
        value = packed[:, 1].reshape(-1, g.kv_heads, g.head_dim).transpose(0, 1).unsqueeze(0)
        for _ in range(self.repeats):
            result = functional.scaled_dot_product_attention(
                self.query, key, value, enable_gqa=self.query.shape[1] != g.kv_heads)
        return result


class Pipeline:
    def __init__(self, store: NativeStore, geometry: Geometry, repeats: int):
        count = geometry.selected_groups * geometry.bytes_per_group
        self.store, self.work = store, AttentionWork(geometry, repeats)
        self.host = [pinned_bytes(count) for _ in range(2)]
        self.device = [torch.empty_like(item, device="cuda") for item in self.host]
        self.copy = torch.cuda.Stream()
        self.copied = [torch.cuda.Event() for _ in range(2)]
        self.finished = [torch.cuda.Event() for _ in range(2)]
        self.active = [False, False]

    def load(self, keys: np.ndarray, slot: int) -> dict[str, int]:
        if self.active[slot]:
            self.copied[slot].synchronize()
        return self.store.fetch(keys, self.host[slot].numpy())

    def launch(self, slot: int) -> torch.Tensor:
        compute = torch.cuda.current_stream()
        with torch.cuda.stream(self.copy):
            if self.active[slot]:
                self.copy.wait_event(self.finished[slot])
            self.device[slot].copy_(self.host[slot], non_blocking=True)
            self.copied[slot].record()
        compute.wait_event(self.copied[slot])
        result = self.work(self.device[slot])
        self.finished[slot].record()
        self.active[slot] = True
        return result

    def run(self, trace: list[np.ndarray], overlap: bool,
            verify_source: torch.Tensor | None = None, groups: int = 0):
        results, stats = [], []
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(self.load, trace[0], 0)
            for step, keys in enumerate(trace):
                slot = step % 2
                stats.append(future.result())
                results.append(self.launch(slot))
                if verify_source is not None:
                    expected = verify_source[expected_rows(keys, groups)].view(torch.uint8).flatten()
                    if not torch.equal(self.device[slot].cpu(), expected):
                        raise RuntimeError(f"Pipeline placement mismatch at job {step}")
                if not overlap:
                    torch.cuda.synchronize()
                if step + 1 < len(trace):
                    future = pool.submit(self.load, trace[step + 1], (step + 1) % 2)
        torch.cuda.synchronize()
        return results, stats


def pipeline_benchmark(lib, path: Path, keys: np.ndarray, source: torch.Tensor,
                       geometry: Geometry, groups: int, trace: list[np.ndarray],
                       capacity: int, trials: int, repeats: int):
    cases = {"serial": [], "double_buffer_overlap": []}
    hit_rates = {name: [] for name in cases}
    cpu_times = {name: [] for name in cases}
    expected = None
    uring = bool(lib.li_uring_compiled() and lib.li_uring_probe() == 0)
    for trial in range(trials + 1):
        names = list(cases)[::1 if trial % 2 else -1]
        for name in names:
            with NativeStore(lib, path, keys, geometry.bytes_per_group, capacity, True, uring=uring) as store:
                pipeline = Pipeline(store, geometry, repeats)
                torch.cuda.synchronize()
                start, cpu = time.perf_counter_ns(), time.process_time_ns()
                results, stats = pipeline.run(trace, name != "serial")
                cpu_ms = (time.process_time_ns() - cpu) / 1e6
                elapsed = (time.perf_counter_ns() - start) / 1e6
                actual = torch.stack(results).cpu()
                if expected is None:
                    expected = _attention_reference(pipeline.work, source, trace, groups)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                if trial:
                    cases[name].append(elapsed)
                    cpu_times[name].append(cpu_ms)
                    hit_rates[name].append(sum(row["hits"] for row in stats) /
                                           (len(trace) * geometry.selected_groups))
    with NativeStore(lib, path, keys, geometry.bytes_per_group, capacity, True, uring=uring) as store:
        Pipeline(store, geometry, repeats).run(trace, True, source, groups)
    report = _pipeline_report(cases, hit_rates, cpu_times, len(trace), repeats)
    report["io_backend"] = "io_uring" if uring else "preadv"
    return report


def _attention_reference(work: AttentionWork, source: torch.Tensor, trace, groups: int):
    values = []
    for request in trace:
        payload = source[expected_rows(request, groups)].view(torch.uint8).flatten().cuda()
        values.append(work(payload).cpu())
    return torch.stack(values)


def tiered_benchmark(lib, path: Path, manifest: np.ndarray, source: torch.Tensor,
                     geometry: Geometry, groups: int, trace: list[np.ndarray], capacity: int):
    from contextlib import ExitStack
    from .tiered import TieredKvPager
    uring = bool(lib.li_uring_compiled() and lib.li_uring_probe() == 0)
    stage = pinned_bytes(geometry.selected_groups * geometry.bytes_per_group)
    gpu = torch.empty_like(stage, device="cuda")
    samples = {"cpu_ssd": [], "gpu_cpu_ssd": []}
    with ExitStack() as stack:
        stores = [stack.enter_context(NativeStore(lib, path, manifest, geometry.bytes_per_group,
                   capacity, True, uring=uring)) for _ in range(2)]
        pager = TieredKvPager(stores[1], manifest, geometry, capacity)
        for step, request in enumerate(trace):
            ordinals = expected_rows(request, groups).numpy()
            expected = source[torch.from_numpy(ordinals)]
            def baseline():
                stores[0].fetch(request, stage.numpy())
                gpu.copy_(stage, non_blocking=True)
            operations = {"cpu_ssd": baseline, "gpu_cpu_ssd": lambda: pager.fetch(ordinals)}
            for name in list(operations)[::1 if step % 2 else -1]:
                elapsed = timed(operations[name])
                actual = gpu.view(torch.bfloat16).reshape_as(expected) if name == "cpu_ssd" else pager.output
                if not torch.equal(actual.cpu(), expected):
                    raise RuntimeError(f"Three-tier mismatch at step {step}: {name}")
                if step >= 8:
                    samples[name].append(elapsed)
        return {"correct_all_steps": True, "io_backend": "io_uring" if uring else "preadv",
                "cpu_resident_bytes_per_case": capacity * geometry.bytes_per_group,
                "native_allocated_bytes_per_case": stores[1].memory_bytes(),
                "gpu_resident_bytes": capacity * geometry.bytes_per_group,
                "gpu_hit_rate_including_warmup": pager.hits / (len(trace) * geometry.selected_groups),
                "h2d_bytes_including_warmup": {"cpu_ssd": len(trace) * stage.numel(),
                    "gpu_cpu_ssd": pager.loaded * geometry.bytes_per_group},
                "storage_io_including_warmup": pager.io_totals,
                "scope": "Full-key SSD index + CPU LRU + GPU LRU + placement, no model execution",
                "cases": {name: summarize(values, stage.numel()) for name, values in samples.items()}}


def _pipeline_report(cases, hit_rates, cpu_times, count: int, repeats: int):
    return {"correct_attention_all_jobs": True, "correct_full_pipeline_transfers": True,
            "jobs_per_trial": count, "sdpa_calls_per_job": repeats,
            "scope": "Four synthetic sessions, known-next-request prefetch, SDPA only; no model or token/s",
            "cases": {name: {"total": summarize(samples),
                "cpu_time": summarize(cpu_times[name]),
                "jobs_per_second": count * 1000 / summarize(samples)["p50_ms"],
                "amortized_job_ms": summarize(samples)["p50_ms"] / count,
                "hit_rate_by_trial": hit_rates[name]} for name, samples in cases.items()}}
