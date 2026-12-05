#!/usr/bin/env python3
"""Isolated-process real-weight inference: native GPU, HF offload and paged swap."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backends/linux"))
MODES = ("dynamic_gpu", "dynamic_cpu_offload", "paged_buffered", "paged_direct")


def save(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(2**20), b""):
            result.update(block)
    return result.hexdigest()


def memory_snapshot() -> dict[str, int]:
    values = {}
    for name in ("status", "smaps_rollup"):
        for line in Path("/proc/self/" + name).read_text().splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[0] in ("VmRSS:", "VmHWM:", "VmLck:", "Pss:"):
                values[parts[0].rstrip(":") + "_bytes"] = int(parts[1]) * 1024
    return values


def load_model(job: dict):
    import torch
    import transformers
    torch.set_num_threads(4)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        job["model_dir"], local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(job["model_dir"], local_files_only=True)
    return model, tokenizer


def make_cache(model, job: dict):
    from transformers.cache_utils import DynamicCache
    from liteinfer_linux.hf_cache import PagedCache
    if job["mode"].startswith("paged_"):
        return PagedCache(model.config, Path(job["scratch"]), job["disk_mib"] * 2**20,
                          cpu_bytes=job["cpu_mib"] * 2**20, page_tokens=job["page_tokens"],
                          max_tokens=job["context"] + job["new_tokens"], dtype=model.dtype,
                          direct=job["mode"] == "paged_direct")
    return DynamicCache(config=model.config, offloading=job["mode"] == "dynamic_cpu_offload")


def input_tokens(tokenizer, count: int, session: int):
    import torch
    text = (f"Session {session}. Explain how an operating system manages virtual memory, "
            "page faults, cache locality and storage scheduling. " )
    unit = tokenizer.encode(text, add_special_tokens=False)
    ids = (unit * (count // len(unit) + 1))[:count]
    return torch.tensor([ids], dtype=torch.long, device="cuda")


def forward(model, tokens, cache):
    return model(tokens, past_key_values=cache, use_cache=True, logits_to_keep=1).logits


def validate_logits(model, tokenizer, job: dict) -> dict:
    import torch
    from transformers.cache_utils import DynamicCache
    native = DynamicCache(config=model.config)
    paged = make_cache(model, {**job, "mode": "paged_direct"})
    equal, difference = True, 0.
    try:
        for step, count in enumerate((63, 3, 65, 1, 1, 1)):
            tokens = input_tokens(tokenizer, count, step)
            expected = forward(model, tokens, native)
            actual = forward(model, tokens, paged)
            equal = equal and torch.equal(expected, actual)
            difference = max(difference, (expected - actual).abs().max().item())
        if not equal:
            raise RuntimeError(f"Real-weight logits differ: max_abs={difference}")
        return {"all_logits_bitwise_equal": equal, "max_abs_difference": difference,
                "chunk_lengths": [63, 3, 65, 1, 1, 1], "swap": paged.stats()}
    finally:
        paged.close()


def warmup(model) -> None:
    import torch
    from transformers.cache_utils import DynamicCache
    tokens = torch.ones((1, 16), dtype=torch.long, device="cuda")
    cache = DynamicCache(config=model.config)
    output = forward(model, tokens, cache)
    forward(model, output[:, -1].argmax(-1).view(1, 1), cache)
    torch.cuda.synchronize()


def prefill(model, inputs, caches, chunk: int, started: float):
    import torch
    current, first_ms = [None] * len(inputs), [0.] * len(inputs)
    for offset in range(0, inputs[0].shape[-1], chunk):
        for index, (tokens, cache) in enumerate(zip(inputs, caches)):
            logits = forward(model, tokens[:, offset:offset + chunk], cache)
            if offset + chunk >= tokens.shape[-1]:
                current[index] = logits[:, -1].argmax(-1).view(1, 1)
                torch.cuda.synchronize()
                first_ms[index] = (time.perf_counter() - started) * 1000
    return current, first_ms


def decode(model, current, caches, count: int, previous: list[float]):
    import torch
    generated = [[token.item()] for token in current]
    durations = []
    intervals = [[] for _ in caches]
    started = time.perf_counter()
    for _ in range(count - 1):
        for index, cache in enumerate(caches):
            begin = time.perf_counter()
            logits = forward(model, current[index], cache)
            current[index] = logits[:, -1].argmax(-1).view(1, 1)
            generated[index].append(current[index].item())
            torch.cuda.synchronize()
            finished = time.perf_counter()
            durations.append((finished - begin) * 1000)
            intervals[index].append((finished - previous[index]) * 1000)
            previous[index] = finished
    return generated, durations, intervals, time.perf_counter() - started


def cache_metrics(caches) -> dict:
    from liteinfer_linux.hf_cache import PagedCache
    if isinstance(caches[0], PagedCache):
        rows = [cache.stats() for cache in caches]
        return {"scope": "sum across sessions; CPU budget excludes tails, scratch and materialization",
                **{key: sum(row[key] for row in rows) for key in rows[0]}}
    values = [tensor for cache in caches for layer in cache.layers
              for tensor in (layer.keys, layer.values) if tensor is not None]
    return {"stored_cpu_tensor_bytes": sum(t.numel() * t.element_size() for t in values if t.device.type == "cpu"),
            "stored_gpu_tensor_bytes": sum(t.numel() * t.element_size() for t in values if t.device.type == "cuda")}


def measure(model, tokenizer, job: dict) -> dict:
    import torch
    warmup(model)
    inputs = [input_tokens(tokenizer, job["context"], i) for i in range(job["sessions"])]
    before = memory_snapshot()
    torch.cuda.reset_peak_memory_stats()
    allocated = torch.cuda.memory_allocated()
    caches = []
    started, cpu = time.perf_counter(), time.process_time()
    try:
        for _ in inputs:
            caches.append(make_cache(model, job))
        current, first = prefill(model, inputs, caches, job["prefill_chunk"], started)
        tokens, latency, intervals, decode_seconds = decode(
            model, current, caches, job["new_tokens"], [started + ms / 1000 for ms in first])
        torch.cuda.synchronize()
        wall, cpu_seconds = time.perf_counter() - started, time.process_time() - cpu
        return {"status": "complete", "wall_seconds": wall, "cpu_seconds": cpu_seconds,
                "ttft_ms_by_session": first, "decode_step_ms": latency,
                "inter_token_ms_by_session": intervals,
                "decode_tokens_per_s": (job["new_tokens"] - 1) * len(caches) / decode_seconds,
                "total_output_tokens_per_s": job["new_tokens"] * len(caches) / wall,
                "gpu_initial_allocated_bytes": allocated,
                "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "memory_before": before, "memory_after": memory_snapshot(),
                "cache": cache_metrics(caches), "generated_token_ids": tokens}
    finally:
        for cache in caches:
            if hasattr(cache, "close"):
                cache.close()


def worker(job: dict) -> dict:
    import torch
    import transformers
    model, tokenizer = load_model(job)
    with torch.inference_mode():
        data = validate_logits(model, tokenizer, job) if job["mode"] == "validate" else measure(model, tokenizer, job)
    return {**data, "environment": {"torch": torch.__version__, "transformers": transformers.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)},
            "geometry": {name: getattr(model.config, name) for name in
                ("model_type", "num_hidden_layers", "num_key_value_heads", "head_dim")}}


def run_worker(job: dict) -> dict:
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                             "--worker", json.dumps(job)], capture_output=True, text=True, timeout=1800)
    if result.returncode:
        raise RuntimeError(f"Inference worker failed ({job['mode']}):\n{result.stderr[-6000:]}")
    return json.loads(result.stdout)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--revision")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scratch", type=Path, default=Path("work/live-kv"))
    parser.add_argument("--contexts", nargs="+", type=int, default=[512, 2048])
    parser.add_argument("--sessions", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--page-tokens", type=int, default=64)
    parser.add_argument("--prefill-chunk", type=int, default=256)
    parser.add_argument("--cpu-mib", type=int, default=16)
    parser.add_argument("--disk-mib", type=int, default=512)
    args = parser.parse_args()
    if not args.worker:
        if not args.model_dir or not args.output or not args.revision:
            parser.error("Require a local snapshot, pinned revision and output")
        if min(args.contexts + args.sessions + [args.trials, args.page_tokens, args.prefill_chunk, args.disk_mib]) <= 0:
            parser.error("Budgets, counts and context lengths must be positive")
        if args.new_tokens < 2 or args.cpu_mib < 0:
            parser.error("Require >=2 output tokens and nonnegative CPU budget")
    return args


def manifest(args) -> dict:
    sources = sorted((ROOT / "backends/linux/liteinfer_linux").glob("*.py")) + [Path(__file__).resolve()]
    return {"schema": 1, "status": "running", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model_id": args.model_id, "revision": args.revision,
            "model_files_sha256": {p.name: digest(p) for p in sorted(args.model_dir.glob("*"))
                                   if p.is_file() and p.suffix in (".json", ".safetensors")},
            "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sources},
            "settings": {key: value for key, value in vars(args).items()
                         if key not in ("worker", "model_dir", "output", "scratch")},
            "scope": "Real pretrained weights; chunked prefill, fixed-length greedy decode, round-robin sessions. "
                     "Buffered/direct ephemeral swap reported separately; host/device caches not controlled. "
                     "O_DIRECT bypasses guest page cache only; not cold SSD or Qwen4. "
                     "Fresh process per trial; model loading excluded, cache construction included. "
                     "VmHWM includes model loading; PSS/RSS are snapshots, CPU LRU budget is not process memory.",
            "runs": []}


def benchmark(args) -> None:
    report = manifest(args)
    base = {key: value for key, value in vars(args).items()
            if key not in ("worker", "contexts", "sessions", "output", "trials")}
    base.update(model_dir=str(args.model_dir.resolve()), scratch=str(args.scratch.resolve()))
    args.scratch.mkdir(parents=True, exist_ok=True)
    report["validation"] = run_worker({**base, "mode": "validate", "context": 256, "sessions": 1})
    save(args.output, report)
    for context in args.contexts:
        for sessions in args.sessions:
            reference = None
            for trial in range(args.trials):
                for mode in MODES[trial % len(MODES):] + MODES[:trial % len(MODES)]:
                    row = run_worker({**base, "context": context, "sessions": sessions, "mode": mode})
                    ids = row["generated_token_ids"]
                    reference = ids if reference is None else reference
                    if ids != reference:
                        raise RuntimeError("Greedy generation differs across cache modes/trials")
                    report["runs"].append(dict(mode=mode, context=context, sessions=sessions, trial=trial, **row))
                    save(args.output, report)
                    print(f"{context=} {sessions=} {trial=} {mode}: {row['decode_tokens_per_s']:.2f} decode token/s", flush=True)
    report["status"], report["all_generated_ids_equal"] = "complete", True
    save(args.output, report)


if __name__ == "__main__":
    arguments_ = arguments()
    if arguments_.worker:
        print(json.dumps(worker(json.loads(arguments_.worker))))
    else:
        benchmark(arguments_)
