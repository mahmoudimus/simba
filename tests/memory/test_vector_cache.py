"""Resident exact vector search: parity, staleness, atomic refresh."""

from __future__ import annotations

import asyncio

import lancedb
import numpy as np
import pyarrow as pa
import pytest

import simba.memory.vector_cache as vc
import simba.memory.vector_db as vdb

DIM = 8


def _rows(n: int, seed: int = 0, start: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(start, start + n):
        v = rng.normal(size=DIM).astype(np.float32)
        v /= np.linalg.norm(v)
        out.append(
            {
                "id": f"m{i:04d}",
                "vector": v.tolist(),
                "type": "SYSTEM" if i % 17 == 0 else "GOTCHA",
                "content": f"c{i}",
                "context": "",
                "confidence": 0.5,
                "createdAt": "2026-01-01",
                "tags": "[]",
                "projectPath": "/p" if i % 2 else "",
                "sessionSource": "s",
                "accessCount": 0,
                "lastAccessedAt": "",
            }
        )
    return out


def test_top_k_spec_example():
    c = vc.VectorCache(["a", "b", "c"], np.array([[1, 0], [0.6, 0.8], [0, 1]]))
    got = c.top_k(np.array([1.0, 0.0]), 2)
    assert [i for i, _ in got] == ["a", "b"]
    assert got[0][1] == pytest.approx(1.0)
    assert got[1][1] == pytest.approx(0.6)


def test_ties_break_by_id():
    c = vc.VectorCache(["z", "a", "m"], np.array([[1, 0], [1, 0], [1, 0]]))
    assert [i for i, _ in c.top_k(np.array([1.0, 0.0]), 2)] == ["a", "m"]


def test_empty_cache():
    assert vc.VectorCache().top_k(np.array([1.0, 0.0]), 3) == []


def test_same_results_as_flat_and_stale_after_write(tmp_path):
    async def run():
        db = await lancedb.connect_async(str(tmp_path / "db"))
        t = await db.create_table("memories", _rows(120))
        rng = np.random.default_rng(1)
        filters = {"projectPath": "/p"}
        for _ in range(20):
            q = rng.normal(size=DIM).astype(np.float32).tolist()
            for flt in (None, filters):
                flat = await vdb.search_memories(t, q, 0.0, 5, flt, use_cache=False)
                hit = await vdb.search_memories(t, q, 0.0, 5, flt, use_cache=True)
                assert [m["id"] for m in hit] == [m["id"] for m in flat]
                for a, b in zip(hit, flat, strict=True):
                    assert a["similarity"] == pytest.approx(b["similarity"], abs=1e-5)
                    assert a["content"] == b["content"]
            d_flat = await vdb.find_duplicates(t, q, -1.0, use_cache=False)
            d_hit = await vdb.find_duplicates(t, q, -1.0, use_cache=True)
            assert d_hit["existing_id"] == d_flat["existing_id"]

        # stale_after_write: a new row identical to the query is found at once.
        q = np.ones(DIM, dtype=np.float32) / np.sqrt(DIM)
        row = _rows(1, seed=9, start=999)[0]
        row["vector"] = q.tolist()
        await t.add([row])
        res = await vdb.search_memories(t, q.tolist(), 0.0, 3, use_cache=True)
        assert res[0]["id"] == "m0999"
        assert res[0]["similarity"] == pytest.approx(1.0, abs=1e-5)

    asyncio.run(run())


def test_reload_policy(tmp_path):
    async def run():
        db = await lancedb.connect_async(str(tmp_path / "db"))
        t = await db.create_table("memories", _rows(10))
        c = vc.VectorCache()
        now = [0.0]
        clock = lambda: now[0]  # noqa: E731
        assert await c.refresh(t, 300, clock=clock) is True
        assert await c.refresh(t, 300, clock=clock) is False
        # access-tracking style update bumps the table version: no reload
        v0 = await t.version()
        await vdb.update_access_tracking(t, ["m0001", "m0002"])
        assert await t.version() > v0
        assert await c.refresh(t, 300, clock=clock) is False
        # add: count changes
        await t.add(_rows(1, start=50))
        assert await c.refresh(t, 300, clock=clock) is True
        assert len(c) == 11
        # delete + add (same count) is caught by the generation bump
        await t.delete("id = 'm0003'")
        await t.add(_rows(1, seed=5, start=60))
        assert await c.refresh(t, 300, clock=clock) is False  # undetected alone
        vdb.note_vector_write()
        assert await c.refresh(t, 300, clock=clock) is True
        # delete changes count
        await t.delete("id = 'm0004'")
        assert await c.refresh(t, 300, clock=clock) is True
        # TTL expiry
        now[0] += 301
        assert await c.refresh(t, 300, clock=clock) is True
        assert await c.refresh(t, 300, clock=clock) is False

    asyncio.run(run())


def test_concurrent_search_during_refresh_sees_whole_snapshot():
    class Slow:
        def __init__(self):
            self.v = 1
            self.n = 100

        async def version(self):
            return self.v

        async def count_rows(self):
            return self.n

        def query(self):
            return self

        def select(self, _):
            return self

        async def to_arrow(self):
            await asyncio.sleep(0.05)
            n = self.n
            return pa.table(
                {
                    "id": [f"r{i}" for i in range(n)],
                    "vector": pa.FixedSizeListArray.from_arrays(
                        pa.array(np.ones(n * 4, dtype=np.float32)), 4
                    ),
                }
            )

    async def run():
        t = Slow()
        c = vc.VectorCache()
        await c.refresh(t)
        t.v, t.n = 2, 200
        seen = set()

        async def searcher():
            for _ in range(40):
                seen.add(len(c.top_k(np.ones(4), 1000)))
                await asyncio.sleep(0.005)

        await asyncio.gather(c.refresh(t), searcher())
        assert seen <= {100, 200}
        assert 200 in seen or len(c) == 200

    asyncio.run(run())
