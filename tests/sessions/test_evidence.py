from __future__ import annotations

import json

import pytest

import simba.config
import simba.neuron.server as server
from simba.rlm.recall import pointers_from_memories
from simba.sessions import evidence, messages


def _index(tmp_path, project, name, *turns):
    transcript = tmp_path / f"{name}.jsonl"
    transcript.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"type": "session_meta", "payload": {"id": name, "cwd": str(project)}},
                *({"message": {"role": "user", "content": turn}} for turn in turns),
            ]
        )
        + "\n"
    )
    messages.index_transcript(transcript, cwd=tmp_path)


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    simba.config.set_value(
        "sessions", "evidence_enabled", True, scope="local", root=tmp_path
    )
    return tmp_path


def test_unextracted_detail_can_be_recovered_without_a_memory_pointer(project):
    _index(project, project, "old", "The old column was prc_usd.")
    _index(
        project, project, "new", "After migration use prc_v2.", "Only for new imports."
    )
    assert pointers_from_memories([], str(project)) == []
    assert json.loads(server.sessions_search("price column"))["hits"] == []
    hit = json.loads(server.sessions_search("migration"))["hits"][0]
    assert hit["session_id"] == "new"
    read = json.loads(server.sessions_read(hit["message_id"]))
    assert [message["text"] for message in read["messages"]] == [
        "After migration use prc_v2.",
        "Only for new imports.",
    ]
    assert json.loads(server.sessions_search("unknown_currency"))["hits"] == []


def test_search_and_direct_read_exclude_foreign_and_unscoped_rows(project):
    _index(project, project, "ours", "Migration evidence")
    _index(project, project / "different-project", "foreign", "Migration secret")
    _index(project, "", "unscoped", "Migration unscoped")
    hits = evidence.search(project, "migration")["hits"]
    assert [hit["session_id"] for hit in hits] == ["ours"]
    for query in ("secret", "unscoped"):
        foreign_id = messages.search(query, cwd=project)[0]["id"]
        assert evidence.read(project, foreign_id) == {"status": "not_found"}


def test_large_messages_are_paginated_and_search_is_bounded(project):
    _index(project, project, "large", *("marker " + "x" * 4000 for _ in range(12)))
    result = evidence.search(project, "marker")
    assert result["more"]
    assert len(result["hits"]) == 8
    assert all(len(hit["snippet"]) <= 384 for hit in result["hits"])
    hit = result["hits"][4]
    rows = evidence.read(project, hit["message_id"], offset=768)["messages"]
    assert len(rows) == 5
    assert all(len(row["text"]) <= 768 for row in rows)
    anchor = next(row for row in rows if row["message_id"] == hit["message_id"])
    assert (anchor["offset"], anchor["total_chars"], anchor["text"]) == (
        768,
        4007,
        "x" * 768,
    )
    assert (
        evidence.read(project, hit["message_id"], offset=-1)["status"]
        == "invalid_range"
    )


def test_disabled_and_missing_index_never_create_database(project):
    assert evidence.search(project, "migration") == {"status": "index_unavailable"}
    simba.config.set_value(
        "sessions", "evidence_enabled", False, scope="local", root=project
    )
    assert evidence.search(project, "migration") == {"status": "disabled"}
    assert evidence.read(project, 1) == {"status": "disabled"}
    assert not (project / ".simba" / "simba.db").exists()
