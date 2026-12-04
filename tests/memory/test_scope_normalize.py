"""Shared worktree memory scopes and repo-scoped migration."""

from __future__ import annotations

import pathlib
import subprocess

import httpx
import pytest

import simba.memory.config
import simba.memory.fts
import simba.memory.server
from simba.memory.vector_db import normalize_project_path, resolve_worktree_root


def _git(*args: str) -> None:
    subprocess.run(["git", *args], check=True, capture_output=True)


def _make_worktree(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    main = tmp_path / "main"
    wt = tmp_path / "wt"
    _git("init", str(main))
    _git(
        "-C",
        str(main),
        "-c",
        "user.name=Simba Test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "--allow-empty",
        "--no-gpg-sign",
        "-m",
        "Initial commit",
    )
    _git("-C", str(main), "worktree", "add", "--detach", str(wt))
    return main, wt


# ---------------------------------------------------------------------------
# Pure resolution helpers
# ---------------------------------------------------------------------------


def test_resolve_worktree_root_detects_linked_worktree(tmp_path) -> None:
    main, wt = _make_worktree(tmp_path)
    assert resolve_worktree_root(wt) == main.resolve()


def test_resolve_worktree_root_from_subdirectory(tmp_path) -> None:
    main, wt = _make_worktree(tmp_path)
    sub = wt / "src" / "pkg"
    sub.mkdir(parents=True)
    assert resolve_worktree_root(sub) == main.resolve()


def test_resolve_worktree_root_primary_checkout_is_none(tmp_path) -> None:
    main = tmp_path / "repo"
    (main / ".git").mkdir(parents=True)
    assert resolve_worktree_root(main) is None


def test_resolve_worktree_root_relative_gitdir(tmp_path) -> None:
    main, wt = _make_worktree(tmp_path)
    (wt / ".git").write_text("gitdir: ../main/.git/worktrees/wt\n")
    assert resolve_worktree_root(wt) == main.resolve()


def test_resolve_worktree_root_no_git_anywhere(tmp_path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    assert resolve_worktree_root(plain) is None


def test_normalize_project_path_folds_worktree_when_enabled(tmp_path) -> None:
    main, wt = _make_worktree(tmp_path)
    assert normalize_project_path(str(wt), resolve_worktrees=True) == str(
        main.resolve()
    )


def test_normalize_project_path_default_keeps_worktree_path(tmp_path) -> None:
    _main, wt = _make_worktree(tmp_path)
    assert normalize_project_path(str(wt)) == str(wt.resolve())


def test_linked_scope_does_not_map_into_a_different_repo(tmp_path) -> None:
    main, wt = _make_worktree(tmp_path)
    (main / "nested" / ".git").mkdir(parents=True)
    linked = wt / "nested"
    linked.mkdir()

    assert normalize_project_path(str(linked), resolve_worktrees=True) == str(linked)


# ---------------------------------------------------------------------------
# Daemon wiring (store / recall / migration)
# ---------------------------------------------------------------------------


def _client(tmp_path, lance_table, mock_embed, cfg) -> httpx.AsyncClient:
    app = simba.memory.server.create_app(cfg)
    app.state.table = lance_table
    app.state.embed = mock_embed
    app.state.embed_query = mock_embed
    app.state.db_path = None
    app.state.cwd = tmp_path
    fts_path = tmp_path / simba.memory.fts.FTS_FILENAME
    simba.memory.fts.init(fts_path, tokenize=cfg.fts_tokenize)
    app.state.fts_path = str(fts_path)
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )


@pytest.mark.asyncio
async def test_store_folds_worktree_scope_by_default(
    tmp_path, lance_table, mock_embed
) -> None:
    main, wt = _make_worktree(tmp_path)
    cfg = simba.memory.config.MemoryConfig(duplicate_threshold=1.01)
    async with _client(tmp_path, lance_table, mock_embed, cfg) as ac:
        resp = await ac.post(
            "/store",
            json={
                "type": "GOTCHA",
                "content": "worktree fact",
                "projectPath": str(wt),
            },
        )
        assert resp.status_code == 200
    rows = await lance_table.query().where("content = 'worktree fact'").to_list()
    assert rows[0]["projectPath"] == str(main.resolve())


@pytest.mark.asyncio
async def test_store_keeps_worktree_scope_when_disabled(
    tmp_path, lance_table, mock_embed
) -> None:
    _main, wt = _make_worktree(tmp_path)
    cfg = simba.memory.config.MemoryConfig(
        scope_normalize_worktrees=False, duplicate_threshold=1.01
    )
    async with _client(tmp_path, lance_table, mock_embed, cfg) as ac:
        resp = await ac.post(
            "/store",
            json={
                "type": "GOTCHA",
                "content": "worktree fact",
                "projectPath": str(wt),
            },
        )
        assert resp.status_code == 200
    rows = await lance_table.query().where("content = 'worktree fact'").to_list()
    assert rows[0]["projectPath"] == str(wt.resolve())


@pytest.mark.asyncio
@pytest.mark.parametrize("hierarchical", [False, True])
async def test_recall_from_worktree_finds_root_scoped_memory(
    tmp_path, lance_table, mock_embed, hierarchical
) -> None:
    main, wt = _make_worktree(tmp_path)
    subdir = wt / "src" if hierarchical else wt
    subdir.mkdir(exist_ok=True)
    cfg = simba.memory.config.MemoryConfig(
        hierarchical_recall=hierarchical, duplicate_threshold=1.01
    )
    async with _client(tmp_path, lance_table, mock_embed, cfg) as ac:
        stored = await ac.post(
            "/store",
            json={
                "type": "GOTCHA",
                "content": "root scoped fact",
                "projectPath": str(main),
            },
        )
        assert stored.status_code == 200
        resp = await ac.post(
            "/recall",
            json={
                "query": "root scoped",
                "projectPath": str(subdir),
                "projectScopes": [str(subdir), str(wt)],
            },
        )
        assert resp.status_code == 200
        assert [m["content"] for m in resp.json()["memories"]] == ["root scoped fact"]


@pytest.mark.asyncio
async def test_linked_worktree_preserves_package_scope(
    tmp_path, lance_table, mock_embed
):
    main, wt = _make_worktree(tmp_path)
    primary_package = main / "src" / "pkg"
    linked_package = wt / "src" / "pkg"
    primary_package.mkdir(parents=True)
    linked_package.mkdir(parents=True)
    cfg = simba.memory.config.MemoryConfig(duplicate_threshold=1.01)
    async with _client(tmp_path, lance_table, mock_embed, cfg) as ac:
        for path, fact in (
            (primary_package, "primary fact"),
            (linked_package, "linked fact"),
        ):
            stored = await ac.post(
                "/store",
                json={"type": "GOTCHA", "content": fact, "projectPath": str(path)},
            )
            assert stored.status_code == 200
        for path in (primary_package, linked_package):
            result = await ac.post(
                "/recall", json={"query": "fact", "projectPath": str(path)}
            )
            assert {m["content"] for m in result.json()["memories"]} == {
                "primary fact",
                "linked fact",
            }
        root_result = await ac.post(
            "/recall", json={"query": "fact", "projectPath": str(main)}
        )
        assert root_result.json()["memories"] == []


@pytest.mark.asyncio
async def test_tool_rule_write_preserves_opaque_project_id(
    tmp_path, lance_table, mock_embed
):
    cfg = simba.memory.config.MemoryConfig(duplicate_threshold=1.01)
    scope = "project-identity"
    async with _client(tmp_path, lance_table, mock_embed, cfg) as ac:
        stored = await ac.post(
            "/store",
            json={
                "type": "TOOL_RULE",
                "content": "opaque project rule",
                "projectPath": scope,
            },
        )
        assert stored.status_code == 200
        result = await ac.post(
            "/recall",
            json={
                "query": "opaque project rule",
                "projectPath": scope,
                "filters": {"types": ["TOOL_RULE"]},
            },
        )
        assert [m["projectPath"] for m in result.json()["memories"]] == [scope]
        listed = await ac.get(
            "/list", params={"type": "TOOL_RULE", "projectPath": scope}
        )
        assert listed.json()["total"] == 1


@pytest.mark.asyncio
async def test_scope_migration_skips_non_path_scopes(
    tmp_path, lance_table, mock_embed
) -> None:
    """Opaque project-id hashes (the rules table's keying) are NOT filesystem
    paths — resolving one relative to the daemon cwd would corrupt the scope.
    Caught live by the first dry-run against the real corpus."""
    cfg = simba.memory.config.MemoryConfig(duplicate_threshold=1.01)
    await lance_table.add(
        [
            {
                "id": "mem_hash",
                "type": "TOOL_RULE",
                "content": "rule scoped by project id",
                "context": "",
                "tags": "[]",
                "confidence": 0.9,
                "sessionSource": "",
                "projectPath": "2e6aaefe98e043f5897ae377b78958ac",
                "createdAt": "2026-01-01T00:00:00Z",
                "lastAccessedAt": "2026-01-01T00:00:00Z",
                "accessCount": 0,
                "vector": [0.1] * 768,
            }
        ]
    )
    async with _client(tmp_path, lance_table, mock_embed, cfg) as ac:
        recall = await ac.post(
            "/recall",
            json={
                "query": "rule scoped by project id",
                "projectPath": "2e6aaefe98e043f5897ae377b78958ac",
            },
        )
        assert [memory["id"] for memory in recall.json()["memories"]] == ["mem_hash"]
        dry = await ac.post("/scopes/normalize", json={})
        assert dry.status_code == 200
        assert dry.json()["folds"] == []
        assert dry.json()["changed"] == 0


@pytest.mark.asyncio
async def test_scope_migration_dry_run_then_run(
    tmp_path, lance_table, mock_embed
) -> None:
    main, wt = _make_worktree(tmp_path)
    other_main, other_wt = _make_worktree(main / "nested")
    cfg = simba.memory.config.MemoryConfig(
        scope_normalize_worktrees=False, duplicate_threshold=1.01
    )
    async with _client(tmp_path, lance_table, mock_embed, cfg) as ac:
        for content, path in (
            ("wt fact one", str(wt)),
            ("wt fact two", str(wt)),
            ("root fact", str(main)),
            ("nested checkout fact", str(other_wt)),
        ):
            resp = await ac.post(
                "/store",
                json={"type": "GOTCHA", "content": content, "projectPath": path},
            )
            assert resp.status_code == 200

        unscoped = await ac.post("/scopes/normalize", json={"run": True})
        assert unscoped.status_code == 422
        endpoint = "/scopes/normalize/repository"
        dry = await ac.post(endpoint, json={"repo": str(wt)})
        assert dry.status_code == 200
        body = dry.json()
        assert body["run"] is False
        assert body["repo"] == str(main.resolve())
        assert body["changed"] == 2
        assert body["folds"] == [
            {"from": str(wt.resolve()), "to": str(main.resolve()), "count": 2}
        ]
        # Dry run persisted nothing.
        rows = await lance_table.query().where("content = 'wt fact one'").to_list()
        assert rows[0]["projectPath"] == str(wt.resolve())

        run = await ac.post(endpoint, json={"repo": str(main), "run": True})
        assert run.status_code == 200
        assert run.json()["changed"] == 2
        rows = await lance_table.query().where("content = 'wt fact one'").to_list()
        assert rows[0]["projectPath"] == str(main.resolve())
        rows = (
            await lance_table.query()
            .where("content = 'nested checkout fact'")
            .to_list()
        )
        assert rows[0]["projectPath"] == str(other_wt.resolve())
        dry_other = await ac.post(endpoint, json={"repo": str(other_main)})
        assert dry_other.json()["changed"] == 1
        retry = await ac.post(endpoint, json={"repo": str(main), "run": True})
        assert retry.json()["changed"] == 0
        # FTS mirror retargeted too.
        with simba.memory.fts.connect(tmp_path / simba.memory.fts.FTS_FILENAME):
            n = (
                simba.memory.fts.MemoryFTS.select()
                .where(simba.memory.fts.MemoryFTS.project_path == str(main.resolve()))
                .count()
            )
        assert n == 3


@pytest.mark.asyncio
async def test_scope_migration_can_retry_after_lance_failure(
    tmp_path, lance_table, mock_embed, monkeypatch
) -> None:
    main, wt = _make_worktree(tmp_path)
    cfg = simba.memory.config.MemoryConfig(scope_normalize_worktrees=False)
    async with _client(tmp_path, lance_table, mock_embed, cfg) as ac:
        stored = await ac.post(
            "/store",
            json={"type": "GOTCHA", "content": "legacy fact", "projectPath": str(wt)},
        )
        assert stored.status_code == 200
        endpoint = "/scopes/normalize/repository"
        payload = {"repo": str(main), "run": True}

        async def fail_update(**_kwargs):
            raise RuntimeError("simulated Lance failure")

        with monkeypatch.context() as failure:
            failure.setattr(lance_table, "update", fail_update)
            with pytest.raises(RuntimeError, match="simulated Lance failure"):
                await ac.post(endpoint, json=payload)
        preview = await ac.post(endpoint, json={"repo": str(main)})
        assert preview.json()["changed"] == 1
        done = await ac.post(endpoint, json=payload)
        assert done.json()["changed"] == 1

    rows = (
        await lance_table.query()
        .where("content = 'legacy fact'")
        .select(["projectPath"])
        .to_list()
    )
    assert rows == [{"projectPath": str(main.resolve())}]
    with simba.memory.fts.connect(tmp_path / simba.memory.fts.FTS_FILENAME):
        assert simba.memory.fts.MemoryFTS.get().project_path == str(main.resolve())
