"""Explicit native I/O; no silent O_DIRECT fallback or global cache dropping."""
import ctypes as ct
import os
from pathlib import Path
import threading

import numpy as np


class StoreStats(ct.Structure):
    _fields_ = [(name, ct.c_uint64) for name in ("hits", "read_calls", "read_bytes", "submission_calls")]

    def as_dict(self) -> dict[str, int]:
        return {name: int(getattr(self, name)) for name, _ in self._fields_}


def library(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path.resolve()), use_errno=True)
    pointer, size = ct.c_void_p, ct.c_size_t
    lib.li_open.argtypes = [ct.c_char_p, pointer, size, size, size, ct.c_int]
    lib.li_open.restype = pointer
    lib.li_close.argtypes, lib.li_close.restype = [pointer], ct.c_int
    lib.li_lookup.argtypes, lib.li_lookup.restype = [pointer, pointer, size, pointer], ct.c_int
    lib.li_fetch.argtypes = [pointer, pointer, size, pointer, ct.POINTER(StoreStats), ct.c_int]
    lib.li_fetch.restype = ct.c_int
    lib.li_uring_probe.argtypes, lib.li_uring_probe.restype = [], ct.c_int
    lib.li_uring_compiled.argtypes, lib.li_uring_compiled.restype = [], ct.c_int
    lib.li_memory_bytes.argtypes, lib.li_memory_bytes.restype = [pointer], size
    return lib


def _raise_os(operation: str) -> None:
    code = ct.get_errno()
    raise OSError(code, f"{operation}: {os.strerror(code)}")


def _keys(keys: np.ndarray) -> np.ndarray:
    if keys.dtype != np.uint64 or keys.ndim != 1 or not len(keys):
        raise ValueError("Keys must be a nonempty uint64 vector")
    if len(np.unique(keys)) != len(keys):
        raise ValueError("Duplicate block IDs are unsupported")
    return np.ascontiguousarray(keys)


class NativeStore:
    """Caller owns block-ID namespace, persisted key manifest and payload file."""
    def __init__(self, lib: ct.CDLL, path: Path, keys: np.ndarray, block_bytes: int,
                 resident_groups: int = 0, direct: bool = False, merge: bool = True, uring: bool = False):
        keys = _keys(keys)
        if (block_bytes <= 0 or block_bytes % 4096 or not 0 <= resident_groups <= len(keys)
                or block_bytes * len(keys) > np.iinfo(np.intp).max):
            raise ValueError("Require aligned blocks and a bounded resident budget")
        self.lib, self.block_bytes, self.merge = lib, block_bytes, merge
        self._lock = threading.Lock()
        self._handle = lib.li_open(os.fsencode(path), keys.ctypes.data, len(keys),
                                   block_bytes, resident_groups, int(direct) | (int(uring) << 1))
        if not self._handle:
            _raise_os("open KV store")

    def _check_open(self) -> None:
        if not self._handle:
            raise ValueError("KV store is closed")

    def lookup(self, keys: np.ndarray) -> np.ndarray:
        keys = _keys(keys)
        result = np.empty(len(keys), dtype=np.uint64)
        with self._lock:
            self._check_open()
            if self.lib.li_lookup(self._handle, keys.ctypes.data, len(keys), result.ctypes.data):
                _raise_os("lookup KV IDs")
        return result

    def fetch(self, keys: np.ndarray, target: np.ndarray) -> dict[str, int]:
        keys = _keys(keys)
        if (target.dtype != np.uint8 or not target.flags.c_contiguous
                or not target.flags.writeable or target.nbytes != len(keys) * self.block_bytes):
            raise ValueError("Target must be an exact-size writable contiguous uint8 buffer")
        stats = StoreStats()
        with self._lock:
            self._check_open()
            if self.lib.li_fetch(self._handle, keys.ctypes.data, len(keys),
                                 target.ctypes.data, ct.byref(stats), int(self.merge)):
                _raise_os("fetch KV blocks")
        return stats.as_dict()

    def close(self) -> None:
        with self._lock:
            if self._handle:
                handle, self._handle = self._handle, None
                if self.lib.li_close(handle):
                    _raise_os("close KV store")

    def memory_bytes(self) -> int:
        with self._lock:
            self._check_open()
            return int(self.lib.li_memory_bytes(self._handle))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
