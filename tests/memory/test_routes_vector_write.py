"""Route-layer vector writes must invalidate the resident vector cache."""

from __future__ import annotations

import httpx
import pytest
import pytest_asyncio

import simba.memory.config
import simba.memory.fts
import simba.memory.server
import simba.memory.vector_db as vector_db

DIM = 768


def _unit(i: int) -> list[float]:
    v = [0.0] * DIM
    v[i] = 1.0
    return v


_VECS = {"alpha memory": _unit(0), "beta memory": _unit(1), "gamma memory": _unit(2)}


@pytest_asyncio.fixture
async def client(tmp_path, memory_config, lance_table, monkeypatch):
    monkeypatch.setattr(
        simba.memory.config, "resolve_vector_cache_enabled", lambda root=None: True
    )

    async def embed(text: str) -> list[float]:
        return _VECS[text]

    app = simba.memory.server.create_app(memory_config)
    app.state.table = lance_table
    app.state.embed = embed
    app.state.embed_query = embed
    app.state.db_path = None
    app.state.cwd = tmp_path
    fts_path = tmp_path / simba.memory.fts.FTS_FILENAME
    simba.memory.fts.init(fts_path, tokenize=memory_config.fts_tokenize)
    app.state.fts_path = str(fts_path)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac, lance_table


async def _store(ac, content: str) -> str:
    resp = await ac.post("/store", json={"type": "GOTCHA", "content": content})
    assert resp.status_code == 200
    assert resp.json()["status"] == "stored"
    return resp.json()["id"]


async def _ids(table, content: str) -> list[str]:
    rows = await vector_db.search_memories(table, _VECS[content], 0.5, 5)
    return [r["id"] for r in rows]


@pytest.mark.asyncio
async def test_replace_at_equal_row_count_is_visible(client):
    ac, table = client
    await _store(ac, "alpha memory")
    beta = await _store(ac, "beta memory")
    assert beta in await _ids(table, "beta memory")  # warm the cache

    # Add gamma, then delete beta: row count returns to the warmed value.
    gamma = await _store(ac, "gamma memory")
    assert (await ac.delete(f"/memory/{beta}")).status_code == 200

    assert gamma in await _ids(table, "gamma memory")
    assert beta not in await _ids(table, "beta memory")
