"""Out-of-tree vLLM 0.34.0 SSD tier; no framework patches or GPU ownership.

The engine supplies namespaced prefix keys and leased CPU buffers. This tier
does not expand an active request beyond vLLM GPU attention capacity.
"""
from collections.abc import Iterable
from importlib.metadata import version
import logging
import operator
from pathlib import Path
from typing import ClassVar

from vllm.v1.kv_offload.base import (LookupResult, Medium, OffloadKey,
                                    OffloadingSpec, ReqContext, RequestOffloadingContext)
from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector
from vllm.v1.kv_offload.tiering.base import JobResult, SecondaryTierManager, TransferJob

from .prefix_ssd import PrefixSSD

logger = logging.getLogger(__name__)


class LiteInferSSDTier(SecondaryTierManager):
    medium: ClassVar[Medium] = Medium.STORAGE

    def __init__(self, offloading_spec: OffloadingSpec, primary_kv_view: memoryview,
                 tier_type: str, directory: str, capacity_bytes: int, depth: int = 8,
                 direct: bool = False, io_backend: str = "auto",
                 native_library: str | None = None, checksum: bool = True,
                 workers: int = 4,
                 checksum_backend: str = "auto",
                 backpressure_detector: BackpressureDetector | None = None):
        if version("vllm") != "0.34.0":
            raise RuntimeError("LiteInferSSDTier requires vllm==0.34.0")
        super().__init__(offloading_spec, primary_kv_view, tier_type, backpressure_detector)
        self._bytes = primary_kv_view.cast("B")
        self._cache = PrefixSSD(Path(directory), capacity_bytes, self.block_size_bytes,
                                depth, direct, io_backend,
                                Path(native_library) if native_library is not None else None,
                                checksum, workers, checksum_backend)
        self._rejected: list[JobResult] = []

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        result = self._cache.lookup(key)
        return {"hit": LookupResult.HIT, "miss": LookupResult.MISS,
                "retry": LookupResult.RETRY}[result]

    def _buffers(self, job: TransferJob) -> list[memoryview]:
        chunks = [operator.index(chunk) for chunk in job.chunk_ids]
        if len(chunks) != len(job.keys) or len(set(chunks)) != len(chunks):
            raise ValueError("Require one distinct CPU chunk per prefix key")
        size = self.block_size_bytes
        if any(chunk < 0 or (chunk + 1) * size > self._bytes.nbytes for chunk in chunks):
            raise ValueError("CPU chunk exceeds the leased primary memoryview")
        return [self._bytes[chunk * size:(chunk + 1) * size] for chunk in chunks]

    def _submit(self, job: TransferJob, write: bool) -> None:
        try:
            buffers = self._buffers(job)
            submit = self._cache.submit_store if write else self._cache.submit_load
            submit(job.job_id, list(job.keys), buffers)
        except (OSError, KeyError, ValueError, TypeError) as error:
            logger.warning("LiteInfer SSD rejected job %s: %s", job.job_id, error)
            self._rejected.append(JobResult(job_id=job.job_id, success=False))

    def submit_store(self, job_metadata: TransferJob) -> None:
        self._submit(job_metadata, True)

    def submit_load(self, job_metadata: TransferJob) -> None:
        self._submit(job_metadata, False)

    def get_finished_jobs(self) -> Iterable[JobResult]:
        results, self._rejected = self._rejected, []
        for completion in self._cache.poll():
            if completion.error is not None:
                logger.error("LiteInfer SSD job %s failed: %s", completion.job_id, completion.error)
            results.append(JobResult(job_id=completion.job_id, success=completion.success,
                                     transfer_time=completion.elapsed_ns / 1e9,
                                     transfer_bytes=completion.transfer_bytes))
        return results

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return RequestOffloadingContext()

    def has_pending_work(self) -> bool:
        return bool(self._rejected) or self._cache.has_pending_work()

    def drain_jobs(self) -> None:
        self._cache.drain()

    def shutdown(self) -> None:
        self._cache.close()
        self._bytes.release()
