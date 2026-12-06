#!/usr/bin/env python3
"""Real-weight agent branches and rollback, plus direct-I/O read coalescing A/B."""
import argparse
import copy
import hashlib
import json
import mmap
from pathlib import Path
import random
import subprocess
import sys
import time

from benchmark_linux_inference import (ROOT, digest, forward, input_tokens,
                                       load_model, manifest, memory_snapshot, save, warmup)

MODES = ("gpu_clone", "paged_replay", "paged_fork_serial", "paged_fork_merged")


def make_cache(model, job):
    from transformers.cache_utils import DynamicCache
    from liteinfer_linux.branch_cache import BranchingCache
    from liteinfer_linux.hf_cache import PagedCache
    if job["mode"] == "gpu_clone":
        return DynamicCache(config=model.config)
    cls = PagedCache if job["mode"] == "paged_replay" else BranchingCache
    options = {} if cls is PagedCache else {"max_branches": job["branches"] + 1,
                 "coalesce_reads": job["mode"] == "paged_fork_merged"}
    return cls(model.config, Path(job["scratch"]), disk_bytes=512 * 2**20, cpu_bytes=0,
               page_tokens=64, max_tokens=job["context"] + 64, dtype=model.dtype,
               direct=True, **options)


class Session:
    def __init__(self, model, job, cache=None, history=()):
        self.model, self.job = model, job
        self.cache = cache if cache is not None else make_cache(model, job)
        self.history, self.saved, self.closed_metrics = list(history), {}, []
        self.rollback_ms = []

    def append(self, tokens):
        output = forward(self.model, tokens, self.cache)
        self.history.append(tokens)
        return output

    def checkpoint(self, name):
        if self.job["mode"].startswith("paged_fork"):
            self.cache.checkpoint(name)
            self.saved[name] = list(self.history)
        elif self.job["mode"] == "gpu_clone":
            self.saved[name] = (copy.deepcopy(self.cache), list(self.history))
        else:
            self.saved[name] = list(self.history)

    def rollback(self, name):
        import torch
        torch.cuda.synchronize()
        started = time.perf_counter()
        if self.job["mode"].startswith("paged_fork"):
            self.cache.rollback(name)
            self.history = list(self.saved[name])
        elif self.job["mode"] == "gpu_clone":
            self.cache = copy.deepcopy(self.saved[name][0])
            self.history = list(self.saved[name][1])
        else:
            self.closed_metrics.append(self.cache.stats())
            self.cache.close()
            self.cache = make_cache(self.model, self.job)
            self.history = []
            for tokens in self.saved[name]:
                self.append(tokens)
        torch.cuda.synchronize()
        self.rollback_ms.append((time.perf_counter() - started) * 1000)

    def close(self):
        self.saved.clear()
        if hasattr(self.cache, "close"):
            self.cache.close()


def branch_outputs(session, tokens):
    a, b, probe = tokens
    session.checkpoint("root")
    outputs = [session.append(a)]
    session.checkpoint("a")
    session.rollback("root")
    outputs.append(session.append(b))
    session.checkpoint("b")
    session.rollback("a")
    outputs.append(session.append(probe))
    session.rollback("b")
    outputs.append(session.append(probe))
    return outputs


def aggregate_metrics(sessions):
    stores, closed = {}, []
    for session in sessions:
        cache = session.cache
        if hasattr(cache, "store"):
            stores[id(cache.store)] = cache.store.stats()
        closed.extend(session.closed_metrics)
    io_keys = ("read_bytes", "written_bytes", "read_calls", "write_calls", "hits",
               "reads", "coalesced_read_groups", "coalesced_read_pages")
    all_stores = list(stores.values())
    return {"io": {key: sum(row.get(key, 0) for row in all_stores + closed) for key in io_keys},
            "live_unique_pages": sum(row["active_pages"] for row in all_stores),
            "live_page_references": sum(row.get("page_references", row["active_pages"]) for row in all_stores),
            "live_shared_pages": sum(row.get("shared_pages", 0) for row in all_stores),
            "checkpoint_tail_bytes": sum(s.cache.stats()["checkpoint_tail_bytes"] for s in sessions
                                           if s.job["mode"].startswith("paged_fork")),
            "rollback_hits": sum(s.cache.stats()["rollback_hits"] for s in sessions
                                  if s.job["mode"].startswith("paged_fork"))}


def run_scenario(model, tokenizer, job):
    import torch
    prefix = input_tokens(tokenizer, job["context"], 0)
    branch_tokens = [(input_tokens(tokenizer, 8, index + 100),
                      input_tokens(tokenizer, 8, index + 200),
                      input_tokens(tokenizer, 1, index + 300)) for index in range(job["branches"])]
    chunks = list(prefix.split(256, dim=-1))
    root, sessions, outputs, fork_ms = None, [], [], []
    before = memory_snapshot()
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_allocated()
    started, cpu = time.perf_counter(), time.process_time()
    try:
        if job["mode"] != "paged_replay":
            root = Session(model, job)
            for tokens in chunks:
                root.append(tokens)
        for index in range(job["branches"]):
            torch.cuda.synchronize()
            begin = time.perf_counter()
            cache = root.cache.fork() if job["mode"].startswith("paged_fork") else (
                copy.deepcopy(root.cache) if root is not None else None)
            session = Session(model, job, cache, chunks if root is not None else ())
            sessions.append(session)
            torch.cuda.synchronize()
            fork_ms.append((time.perf_counter() - begin) * 1000)
            if root is None:
                for tokens in chunks:
                    session.append(tokens)
            outputs.extend(branch_outputs(session, branch_tokens[index]))
        torch.cuda.synchronize()
        elapsed, cpu_seconds = time.perf_counter() - started, time.process_time() - cpu
        metrics = aggregate_metrics(sessions + ([root] if root is not None else []))
        hashes = [hashlib.sha256(t.cpu().view(torch.uint8).numpy().tobytes()).hexdigest() for t in outputs]
        return {"status": "complete", "wall_seconds": elapsed, "cpu_seconds": cpu_seconds,
                "fork_or_construct_ms": fork_ms, "rollback_ms": [v for s in sessions for v in s.rollback_ms],
                "logits_sha256": hashes, "gpu_initial_allocated_bytes": initial,
                "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "memory_before": before, "memory_after": memory_snapshot(), **metrics}
    finally:
        for session in sessions + ([root] if root is not None else []):
            session.close()


def worker(job):
    import torch
    import transformers
    model, tokenizer = load_model(job)
    with torch.inference_mode():
        warmup(model)
        result = run_scenario(model, tokenizer, job)
    result["environment"] = {"torch": torch.__version__, "transformers": transformers.__version__,
                             "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}
    return result


def read_micro(scratch):
    from liteinfer_linux.shared_store import SharedPageStore
    page_bytes, pages, rows = 256 * 1024, 128, []
    with SharedPageStore(scratch, page_bytes, pages, direct=True) as store:
        with mmap.mmap(-1, pages * page_bytes) as raw:
            view = memoryview(raw)
            try:
                refs = []
                for index in range(pages):
                    view[:page_bytes] = bytes([index]) * page_bytes
                    refs.append(store.write(view[:page_bytes]))
                store.sync()
                for layout in ("sequential", "shuffled"):
                    order = list(range(pages))
                    if layout == "shuffled":
                        random.Random(17).shuffle(order)
                    ordered = [refs[i] for i in order]
                    for trial in range(3):
                        modes = ("per_page", "merged_1mib") if trial % 2 == 0 else ("merged_1mib", "per_page")
                        for mode in modes:
                            rows.append(read_sample(store, ordered, view, mode, layout, trial))
                            for index, expected in enumerate(order):
                                if view[index * page_bytes:(index + 1) * page_bytes] != bytes([expected]) * page_bytes:
                                    raise RuntimeError("Read coalescing reordered or corrupted a page")
            finally:
                view.release()
    return rows


def read_sample(store, refs, view, mode, layout, trial):
    before = store.stats()
    started, cpu = time.perf_counter(), time.process_time()
    batch = 4 if mode == "merged_1mib" else 1
    for start in range(0, len(refs), batch):
        block = view[start * store.page_bytes:(start + batch) * store.page_bytes]
        if batch == 1:
            store.read_into(refs[start], block)
        else:
            store.read_many_into(refs[start:start + batch], block)
    elapsed, cpu_seconds = time.perf_counter() - started, time.process_time() - cpu
    after = store.stats()
    return {"mode": mode, "layout": layout, "trial": trial, "wall_seconds": elapsed,
            "cpu_seconds": cpu_seconds, "payload_mib_per_s": len(view) / 2**20 / elapsed,
            **{key: after[key] - before[key] for key in ("read_calls", "read_bytes", "hits")}}


def benchmark(args):
    report = manifest(args)
    source = Path(__file__).resolve()
    report["source_sha256"][str(source.relative_to(ROOT))] = digest(source)
    report["scope"] = ("Direct I/O, CPU LRU=0. Explicit same-model branch handles, not automatic prefix hashing. "
                       "Four retained branches; checkpoint root/A/B, revisit A/B, one-token probe. "
                       "Wall time includes cache setup, prefix forward, clone/checkpoint/rollback and branch forward; "
                       "model loading/tokenization and output hashing excluded. Not decode token/s. "
                       "WSL2 guest O_DIRECT is not bare-metal or cold SSD.")
    args.scratch.mkdir(parents=True, exist_ok=True)
    for context in args.contexts:
        reference = None
        for trial in range(args.trials):
            for mode in MODES[trial % 4:] + MODES[:trial % 4]:
                job = {"model_dir": str(args.model_dir.resolve()), "scratch": str(args.scratch.resolve()),
                       "context": context, "mode": mode, "branches": args.branches}
                run = subprocess.run([sys.executable, str(source), "--worker", json.dumps(job)],
                                     capture_output=True, text=True, timeout=1800)
                if run.returncode:
                    raise RuntimeError(run.stderr[-6000:])
                row = json.loads(run.stdout)
                reference = row["logits_sha256"] if reference is None else reference
                if row["logits_sha256"] != reference:
                    raise RuntimeError("Branch/rollback logits differ between modes or trials")
                report["runs"].append(dict(context=context, mode=mode, trial=trial, **row))
                save(args.output, report)
                print(f"{context=} {trial=} {mode}: {row['wall_seconds']:.3f}s", flush=True)
    report["direct_read_ab"] = read_micro(args.scratch)
    report.update(status="complete", all_branch_logits_equal=True)
    save(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--revision")
    parser.add_argument("--contexts", nargs="+", type=int, default=[512, 2048])
    parser.add_argument("--branches", type=int, default=4)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--scratch", type=Path, default=Path("work/branch-kv"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(json.loads(args.worker))))
    else:
        if not args.model_dir or not args.revision or not args.output:
            parser.error("Require a local snapshot, revision and output")
        if min(args.contexts + [args.branches, args.trials]) < 1 or args.branches > 7:
            parser.error("Positive counts and 1..7 branches are required")
        benchmark(args)
