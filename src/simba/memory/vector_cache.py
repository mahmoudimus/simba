"""Resident exact cosine search over the memories table.

Holds only ids and a row-normalised float32 matrix (content is fetched from
LanceDB for the winning rows). The snapshot is keyed on the table version and
swapped atomically, so a concurrent search sees either the old or the new
matrix, never a half-built one.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
import typing

import numpy as np

_generation = 0


def bump_generation() -> None:
    """Call after any in-process write that adds/removes/changes a vector."""
    global _generation
    _generation += 1


def vector_generation() -> int:
    return _generation


@dataclasses.dataclass(frozen=True)
class Snapshot:
    version: int | None
    count: int | None
    generation: int
    loaded_at: float
    ids: tuple[str, ...]
    matrix: np.ndarray  # (n, d) float32, rows unit-normalised


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32, copy=False)


class VectorCache:
    """Exact top-k cosine over an in-memory matrix."""

    def __init__(
        self,
        ids: typing.Sequence[str] = (),
        matrix: np.ndarray | None = None,
        version: int | None = None,
    ) -> None:
        if matrix is None:
            matrix = np.zeros((0, 0), dtype=np.float32)
        self._snap = Snapshot(
            version,
            None,
            -1,
            0.0,
            tuple(ids),
            _normalise(np.asarray(matrix, dtype=np.float32)) if len(ids) else matrix,
        )
        self._lock: asyncio.Lock | None = None

    @property
    def version(self) -> int | None:
        return self._snap.version

    def __len__(self) -> int:
        return len(self._snap.ids)

    @property
    def dim(self) -> int | None:
        return int(self._snap.matrix.shape[1]) if len(self) else None

    def top_k(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        """Top-``k`` ``(id, cosine)`` by similarity desc, ties by id asc."""
        snap = self._snap  # single read: atomic w.r.t. refresh
        n = len(snap.ids)
        if n == 0 or k <= 0:
            return []
        q = np.asarray(query, dtype=np.float32).ravel()
        norm = float(np.linalg.norm(q))
        if norm > 0:
            q = q / norm
        sims = snap.matrix @ q
        k = min(k, n)
        if k < n:
            # Include every row tied with the k-th so the id tie-break is exact.
            kth = np.partition(sims, n - k)[n - k]
            idx = np.nonzero(sims >= kth)[0]
        else:
            idx = np.arange(n)
        order = sorted(idx.tolist(), key=lambda i: (-float(sims[i]), snap.ids[i]))
        return [(snap.ids[i], float(sims[i])) for i in order[:k]]

    def _fresh(self, count: int, max_age: float, now: float) -> bool:
        snap = self._snap
        return (
            snap.count == count
            and snap.generation == _generation
            and (now - snap.loaded_at) < max_age
        )

    async def refresh(
        self,
        table: typing.Any,
        max_age: float = 300.0,
        *,
        clock: typing.Callable[[], float] = time.monotonic,
    ) -> bool:
        """Reload when vectors may have changed. Returns True if reloaded.

        Table *version* is deliberately not the key: access-count updates bump
        it on every recall. Reload when the row count differs, an in-process
        vector write bumped the generation, or the snapshot is older than
        ``max_age`` seconds (backstop for writes from other processes).
        """
        if self._lock is None:
            self._lock = asyncio.Lock()
        if self._fresh(await table.count_rows(), max_age, clock()):
            return False
        async with self._lock:
            gen = _generation
            count = await table.count_rows()
            if self._fresh(count, max_age, clock()):
                return False
            version = await table.version()
            arrow = await table.query().select(["id", "vector"]).to_arrow()
            ids = tuple(arrow.column("id").to_pylist())
            if ids:
                col = arrow.column("vector").combine_chunks()
                m = col.values.to_numpy(zero_copy_only=False).reshape(len(ids), -1)
                m = _normalise(np.asarray(m, dtype=np.float32))
            else:
                m = np.zeros((0, 0), dtype=np.float32)
            self._snap = Snapshot(
                version, len(ids), gen, clock(), ids, m
            )  # atomic swap
            return True


_CACHES: dict[int, tuple[typing.Any, VectorCache]] = {}


def cache_for(table: typing.Any) -> VectorCache:
    """One cache per live table object (holds a ref so ``id`` is not reused)."""
    key = id(table)
    hit = _CACHES.get(key)
    if hit is None or hit[0] is not table:
        _CACHES.clear()  # a replaced table (e.g. after reembed) drops the old matrix
        hit = (table, VectorCache())
        _CACHES[key] = hit
    return hit[1]
