"""Reference-counted immutable pages and contiguous, checksum-verified reads."""
import errno
import hashlib
import time

from .live_store import LivePageStore, PageRef


class SharedPageStore(LivePageStore):
    def __init__(self, *args: object, **kwargs: object):
        super().__init__(*args, **kwargs)
        self._references: dict[PageRef, int] = {}
        self._accesses: dict[PageRef, tuple[int, int]] = {}
        self.sessions = 0
        self.session_limit = 8
        self._counts.update(coalesced_read_groups=0, coalesced_read_pages=0)

    def open_session(self) -> None:
        with self._lock:
            self._check_open()
            if self.sessions >= self.session_limit:
                raise MemoryError("KV family branch budget exhausted")
            self.sessions += 1

    def close_session(self) -> None:
        with self._lock:
            if self.sessions <= 0:
                raise RuntimeError("KV family session reference underflow")
            self.sessions -= 1
            if self.sessions == 0:
                self.close()

    def write(self, data: memoryview) -> PageRef:
        with self._lock:
            ref = super().write(data)
            self._references[ref] = 1
            self._accesses[ref] = (0, 0)
            return ref

    def retain(self, ref: PageRef) -> None:
        with self._lock:
            self._check_ref(ref)
            self._references[ref] += 1

    def release(self, ref: PageRef) -> None:
        with self._lock:
            self._check_ref(ref)
            count = self._references[ref]
            if count == 1:
                super().release(ref)
                del self._references[ref]
                del self._accesses[ref]
            else:
                self._references[ref] = count - 1

    def _record_access(self, ref: PageRef) -> None:
        count, _ = self._accesses[ref]
        self._accesses[ref] = (count + 1, time.monotonic_ns())

    def heat(self, ref: PageRef) -> dict[str, int]:
        with self._lock:
            self._check_ref(ref)
            count, recent = self._accesses[ref]
            return {"access_count": count, "last_access_monotonic_ns": recent}

    def read_into(self, ref: PageRef, target: memoryview) -> None:
        with self._lock:
            super().read_into(ref, target)
            self._record_access(ref)

    def read_many_into(self, refs: list[PageRef], target: memoryview) -> None:
        view = memoryview(target)
        if not view.c_contiguous or view.readonly:
            raise ValueError("Expected a contiguous writable page batch")
        view = view.cast("B")
        if len(view) != len(refs) * self.page_bytes:
            raise ValueError("Page batch buffer size differs from references")
        with self._lock:
            self._check_open()
            for ref in refs:
                self._check_ref(ref)
            self._counts["reads"] += len(refs)
            misses = self._resident_reads(refs, view)
            for group in self._consecutive_groups(misses, refs):
                self._read_group(group, refs, view)
            for ref in refs:
                self._record_access(ref)

    def _resident_reads(self, refs: list[PageRef], view: memoryview) -> list[int]:
        misses = []
        for index, ref in enumerate(refs):
            if ref in self._resident:
                view[index * self.page_bytes:(index + 1) * self.page_bytes] = self._resident[ref]
                self._resident.move_to_end(ref)
                self._counts["hits"] += 1
            else:
                misses.append(index)
        return misses

    @staticmethod
    def _consecutive_groups(misses: list[int], refs: list[PageRef]) -> list[list[int]]:
        groups: list[list[int]] = []
        for index in misses:
            if (groups and index == groups[-1][-1] + 1
                    and refs[index].slot == refs[groups[-1][-1]].slot + 1):
                groups[-1].append(index)
            else:
                groups.append([index])
        return groups

    def _read_group(self, group: list[int], refs: list[PageRef], view: memoryview) -> None:
        first, last = group[0], group[-1]
        block = view[first * self.page_bytes:(last + 1) * self.page_bytes]
        self._read_all(refs[first].slot * self.page_bytes, block)
        if len(group) > 1:
            self._counts["coalesced_read_groups"] += 1
            self._counts["coalesced_read_pages"] += len(group)
        for index in group:
            page = view[index * self.page_bytes:(index + 1) * self.page_bytes]
            if hashlib.sha256(page).digest() != self._active[refs[index]]:
                raise OSError(errno.EIO, "KV swap checksum mismatch")
            self._counts["read_bytes"] += self.page_bytes
            self._cache(refs[index], page)

    def stats(self) -> dict[str, int]:
        with self._lock:
            counts = list(self._references.values())
            return {**super().stats(), "family_sessions": self.sessions,
                    "page_references": sum(counts),
                    "shared_pages": sum(count > 1 for count in counts),
                    "reference_saved_bytes": sum(count - 1 for count in counts) * self.page_bytes}

    def close(self) -> None:
        with self._lock:
            super().close()
            self._references.clear()
            self._accesses.clear()
