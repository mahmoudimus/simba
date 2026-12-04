"""A fresh linked worktree receives all three Simba retrieval lanes."""

from __future__ import annotations

import asyncio
import json
import pathlib
import subprocess

import pytest

import simba.config
import simba.db
import simba.hooks._memory_client
import simba.neuron.server
import simba.rlm.service
import simba.rlm.transcripts
import simba.search.project_memory
import simba.search.qmd


def _git(cwd: pathlib.Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.mark.asyncio
async def test_codex_prompt_recalls_memory_transcript_and_rag_in_fresh_worktree(
    tmp_path, monkeypatch, async_client
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(
        repo,
        "-c",
        "user.name=Simba",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "--allow-empty",
        "-m",
        "initial",
    )
    worktree = tmp_path / "codex-worktree"

    global_config = tmp_path / "global.toml"
    global_config.write_text("[rlm]\ninject_pointers = false\n")
    monkeypatch.setattr(simba.config, "_global_path", lambda: global_config)
    simba.config.set_value("rlm", "inject_pointers", True, root=repo)
    simba.search.project_memory.add_fact("SQLite RAG continuity", cwd=repo)

    transcript_id = "source-session"
    transcripts = tmp_path / "transcripts"
    (transcripts / transcript_id).mkdir(parents=True)
    (transcripts / transcript_id / "transcript.md").write_text("Transcript evidence")
    monkeypatch.setattr(simba.rlm.transcripts, "_TRANSCRIPTS_ROOT", transcripts)
    monkeypatch.setattr(simba.rlm.service, "_SERVICE", None)

    stored = await async_client.post(
        "/store",
        json={
            "type": "WORKING_SOLUTION",
            "content": "Semantic continuity witness",
            "projectPath": str(repo),
            "sessionSource": transcript_id,
        },
    )
    assert stored.status_code == 200

    _git(repo, "worktree", "add", "--detach", str(worktree))
    assert not (worktree / ".simba").exists()
    assert simba.db.get_db_path(worktree) == simba.db.get_db_path(repo)

    monkeypatch.setattr(simba.search.qmd, "is_available", lambda: True)
    monkeypatch.setattr(
        simba.search.qmd,
        "collection_paths",
        lambda _config: {
            "canonical": str(repo),
        },
    )

    def search(_query, *, max_results, collection):
        assert collection == "canonical"
        return [
            {"path": "canonical/notes.md", "snippet": "QMD continuity", "score": "1"}
        ]

    monkeypatch.setattr(simba.search.qmd, "search", search)

    # The daemon dispatches the hook in a worker thread. Bridge its synchronous
    # recall call back to the real ASGI endpoint on the test event loop.
    loop = asyncio.get_running_loop()

    def loopback(url, **kwargs):
        assert url.endswith("/recall")
        return asyncio.run_coroutine_threadsafe(
            async_client.post("/recall", **kwargs), loop
        ).result(timeout=10)

    monkeypatch.setattr(simba.hooks._memory_client.httpx, "post", loopback)
    result = await async_client.post(
        "/hook/prompt_submit",
        json={
            "prompt": "Find the continuity witness for this worktree",
            "cwd": str(worktree),
        },
        headers={"X-Simba-Client": "codex"},
    )
    assert result.status_code == 200
    body = result.json()
    assert body["memory_count"] == 1
    context = body["additional_context"]
    assert "Semantic continuity witness" in context
    assert "<rlm-pointers>" in context and transcript_id in context
    assert "SQLite RAG continuity" in context
    assert "QMD continuity" in context
    assert not (worktree / ".simba").exists()

    grep = json.loads(
        simba.neuron.server.rlm_grep(transcript_id, "Transcript evidence")
    )
    assert grep["matches"][0]["match_text"] == "Transcript evidence"
