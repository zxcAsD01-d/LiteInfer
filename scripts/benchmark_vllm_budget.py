"""Native vLLM engine baseline, with optional native CPU prefix offload."""
from importlib import metadata
from dataclasses import asdict
import hashlib
import os
from pathlib import Path
import re
import tempfile
import time


def engine_options(job, total_bytes):
    options = {"model": job["model_dir"], "tokenizer": job["model_dir"],
        "dtype": "bfloat16", "trust_remote_code": False, "seed": 71,
        "gpu_memory_utilization": (job["budget_mib"] - job["headroom_mib"]) * 2**20 / total_bytes,
        "max_model_len": job["context"] + job["new_tokens"],
        "max_num_seqs": job["sessions"], "max_num_batched_tokens": job["prefill_chunk"],
        "enable_chunked_prefill": True, "enable_prefix_caching": True,
        "enforce_eager": True, "compilation_config": {"mode": 0},
        "disable_log_stats": False}
    backend = job.get("vllm_attention_backend", "auto")
    if backend != "auto":
        options["attention_config"] = {"backend": backend}
    if job.get("vllm_kv_mib") is not None:
        options["kv_cache_memory_bytes"] = job["vllm_kv_mib"] * 2**20
    if job["mode"] == "vllm_offload":
        from liteinfer_linux.vllm_config import VllmCPUOffload
        options["kv_transfer_config"] = VllmCPUOffload(job["cpu_mib"] * 2**20).to_vllm()
    elif job["mode"] in ("vllm_ssd", "vllm_fs"):
        from liteinfer_linux.vllm_config import VllmSSDOffload
        recipe = VllmSSDOffload(job["cpu_mib"] * 2**20, directory=Path(job["scratch"]),
            disk_bytes=job["disk_mib"] * 2**20, native_library=Path(job["native_library"]),
            direct=job["ssd_direct"], checksum_backend=job.get("ssd_checksum_backend", "auto"))
        config = recipe.to_vllm()
        if job["mode"] == "vllm_fs":
            config.kv_connector_extra_config["secondary_tiers"] = [
                {"type": "fs", "root_dir": job["scratch"], "n_read_threads": 4, "n_write_threads": 4}]
        options["kv_transfer_config"] = config
    return options


def output_metrics(outputs):
    metrics = [output.metrics for output in outputs]
    if any(metric is None for metric in metrics):
        raise RuntimeError("vLLM request timing metrics are unavailable")
    seconds = max(metric.last_token_ts for metric in metrics) - min(metric.first_token_ts for metric in metrics)
    if seconds <= 0:
        raise RuntimeError("Invalid vLLM decode timing interval")
    return {"decode_tokens_per_s": sum(len(output.outputs[0].token_ids) - 1 for output in outputs) / seconds,
            "ttft_ms_by_session": [metric.first_token_latency * 1000 for metric in metrics],
            "generated_token_ids": [output.outputs[0].token_ids for output in outputs],
            "num_cached_tokens": [output.num_cached_tokens for output in outputs]}


def replay_history(engine, tokenizer, prompts, sampling, job):
    """Evict original prefixes through real requests; never reset the SSD tier."""
    from benchmark_linux_inference import input_tokens
    rollback = [{"prompt_token_ids": prompt["prompt_token_ids"][:job["context"] // 2]} for prompt in prompts]
    tail = input_tokens(tokenizer, job["context"] // 4, 900).cpu().flatten().tolist()
    fork = [{"prompt_token_ids": prompt["prompt_token_ids"][:job["context"] - len(tail)] + tail}
            for prompt in prompts]
    results = {}
    for name, selected in (("repeat", prompts), ("rollback", rollback), ("fork", fork)):
        for index in range(job["history_churn"]):
            tokens = input_tokens(tokenizer, job["context"], 100 + index).cpu().flatten().tolist()
            engine.generate([{"prompt_token_ids": tokens}], sampling, use_tqdm=False)
        before = cache_metrics(engine)
        started = time.perf_counter()
        outputs = engine.generate(selected, sampling, use_tqdm=False)
        results[name] = {"wall_seconds": time.perf_counter() - started, **output_metrics(outputs),
                         "cache_metrics_before": before,
                         "cache_metrics": cache_metrics(engine)}
    return {**results.pop("repeat"), "variants": results, "churn_requests_per_case": job["history_churn"]}


def cache_metrics(engine):
    return [asdict(metric) for metric in engine.get_metrics()
            if "prefix_cache" in metric.name or "kv_offload" in metric.name]


def offload_options(options):
    config = options.get("kv_transfer_config")
    if config is None:
        return None
    return {"kv_connector": config.kv_connector, "kv_role": config.kv_role,
            "kv_connector_extra_config": config.kv_connector_extra_config}


def curand_headers():
    candidates = []
    for distribution in metadata.distributions():
        if not distribution.metadata.get("Name", "").startswith("nvidia-curand"):
            continue
        headers = {}
        for entry in distribution.files or []:
            if entry.name.startswith("curand") and entry.suffix == ".h":
                headers[entry.name] = Path(distribution.locate_file(entry)).read_bytes()
        if "curand.h" in headers:
            version = tuple(map(int, re.findall(r"\d+", distribution.metadata.get("Version", "0"))))
            candidates.append((version, headers))
    return max(candidates, key=lambda item: item[0])[1] if candidates else {}


def configure_cuda_headers():
    """Expose cuRAND alone at a stable content-addressed path for JIT reuse."""
    headers = curand_headers()
    if not headers:
        return 0
    key = hashlib.sha256(b"".join(name.encode() + data for name, data in sorted(headers.items()))).hexdigest()
    root = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    directory = root / "liteinfer/cuda-headers" / key
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in headers.items():
        target = directory / name
        if target.is_file() and target.read_bytes() == data:
            continue
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as file:
            temporary = Path(file.name)
            try:
                file.write(data)
                file.close()
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
    previous = [p for p in os.environ.get("CPATH", "").split(os.pathsep) if p and p != str(directory)]
    os.environ["CPATH"] = os.pathsep.join([str(directory), *previous])
    return len(headers)


def configure_workspace(job):
    size = job.get("vllm_workspace_mib")
    if size is None:
        return
    if type(size) is not int or size <= 0:
        raise ValueError("FlashInfer workspace must be a positive integer MiB count")
    os.environ["VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE"] = str(size * 2**20)


def configure_pinned_memory(job):
    enabled = job.get("vllm_wsl_pin_memory")
    if enabled is None:
        return
    if type(enabled) is not bool:
        raise ValueError("WSL pinned-memory override must be boolean")
    os.environ["VLLM_WSL2_ENABLE_PIN_MEMORY"] = "1" if enabled else "0"


def measure(job):
    configure_workspace(job)
    configure_pinned_memory(job)
    header_paths = configure_cuda_headers()
    import torch
    import transformers
    import vllm
    from vllm import envs
    from vllm.platforms import current_platform
    from benchmark_linux_inference import input_tokens, memory_snapshot
    from vllm import LLM, SamplingParams
    tokenizer = transformers.AutoTokenizer.from_pretrained(job["model_dir"], local_files_only=True)
    prompts = [{"prompt_token_ids": input_tokens(tokenizer, job["context"], index).cpu().flatten().tolist()}
               for index in range(job["sessions"])]
    options = engine_options(job, torch.cuda.get_device_properties(0).total_memory)
    engine = LLM(**options)
    sampling = SamplingParams(temperature=0, max_tokens=job["new_tokens"],
                              min_tokens=job["new_tokens"], ignore_eos=True)
    engine.generate([{"prompt_token_ids": [1] * 16}],
                    SamplingParams(temperature=0, max_tokens=2, ignore_eos=True), use_tqdm=False)
    engine.reset_prefix_cache()
    before = memory_snapshot()
    started, cpu = time.perf_counter(), time.process_time()
    outputs = engine.generate(prompts, sampling, use_tqdm=False)
    wall, cpu_seconds = time.perf_counter() - started, time.process_time() - cpu
    measured = output_metrics(outputs)
    cold_metrics = cache_metrics(engine)
    history = replay_history(engine, tokenizer, prompts, sampling, job) if job["history_churn"] else None
    if history is not None:
        history["output_equal_to_cold"] = history["generated_token_ids"] == measured["generated_token_ids"]
    return {"wall_seconds": wall, "cpu_seconds_parent_only": cpu_seconds,
            **measured, "history_replay": history,
            "cache_metrics_after_cold": cold_metrics, "cache_metrics_final": cache_metrics(engine),
            "memory_before_parent_only": before, "memory_after_parent_only": memory_snapshot(),
            "engine_options": {k: v for k, v in options.items() if k not in ("model", "tokenizer", "kv_transfer_config")},
            "cuda_curand_headers_copied": header_paths,
            "offload_options": offload_options(options),
            "environment": {"vllm": vllm.__version__, "torch": torch.__version__,
                "transformers": transformers.__version__, "cuda": torch.version.cuda,
                "flashinfer_workspace_config_bytes": envs.VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE,
                "wsl_pin_memory_requested": envs.VLLM_WSL2_ENABLE_PIN_MEMORY,
                "platform_pin_memory_available": current_platform.is_pin_memory_available(),
                "gpu": torch.cuda.get_device_name(0)},
            "measurement_scope": "Native vLLM scheduler; prefix caching enabled, cold prefix timed. "
                "CPU/PSS here cover the parent only; compare whole-device GPU samples, not parent torch memory. "
                "Native CPU connector reuses evicted prefixes; not active-context SSD expansion."}
