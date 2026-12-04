"""Prove checkout and repository identity with real Git linked worktrees."""

from __future__ import annotations

import pathlib
import subprocess

import simba.config
import simba.config_cli
import simba.db
import simba.git_roots
import simba.memory.vector_db
import simba.search.qmd
import simba.search.qmd_index
import simba.search.rag_context


def _git(cwd: pathlib.Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(cwd), "-c", "core.hooksPath=/dev/null", *args],
        check=True,
        capture_output=True,
    )


def _worktree(
    tmp_path: pathlib.Path, *, external_dir: pathlib.Path | None = None
) -> tuple[pathlib.Path, pathlib.Path]:
    repo = tmp_path / "repo"
    repo.mkdir()
    args = [f"--separate-git-dir={external_dir}"] if external_dir else []
    _git(repo, "init", "--quiet", *args)
    if external_dir is not None:
        _git(repo, "config", "core.worktree", str(repo))
    _git(
        repo,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.test",
        "commit",
        "--quiet",
        "--allow-empty",
        "--no-gpg-sign",
        "-m",
        "fixture",
    )
    linked = tmp_path / "linked"
    _git(repo, "worktree", "add", "--quiet", "--detach", str(linked))
    return repo, linked


def test_linked_worktrees_share_project_state_and_config(tmp_path, monkeypatch):
    monkeypatch.setattr(simba.config, "_global_path", lambda: tmp_path / "global.toml")
    repo, linked = _worktree(tmp_path.resolve())
    nested = linked / "src"
    nested.mkdir()

    assert simba.db.find_repo_root(nested) == linked
    assert simba.db.find_repository_root(nested) == repo
    assert simba.memory.vector_db.resolve_worktree_root(nested) == repo
    assert simba.db.get_db_path(nested) == repo / ".simba" / "simba.db"
    assert simba.db.resolve_project_id(nested) == simba.db.resolve_project_id(repo)
    with simba.db.get_db(repo) as conn:
        conn.execute("CREATE TABLE fixture_state (content TEXT)")
        conn.execute("INSERT INTO fixture_state VALUES ('shared state')")
        conn.commit()
    with simba.db.get_db(nested) as conn:
        assert (
            conn.execute("SELECT content FROM fixture_state").fetchone()[0]
            == "shared state"
        )

    simba.config.set_value("project", "project_id", "shared", root=nested)
    monkeypatch.chdir(nested)
    assert simba.config.load("project").project_id == "shared"
    assert simba.config.load("project", root=repo).project_id == "shared"
    assert not (linked / ".simba").exists()


def test_linked_checkout_with_external_git_dir(tmp_path):
    root = tmp_path.resolve()
    repo, linked = _worktree(root, external_dir=root / "metadata")
    assert simba.git_roots.resolve(linked) == simba.git_roots.GitRoots(linked, repo)
    _git(repo, "config", "--unset", "core.worktree")
    assert simba.git_roots.resolve(linked) == simba.git_roots.GitRoots(linked, linked)


def test_config_editor_targets_primary_checkout(tmp_path, monkeypatch):
    repo, linked = _worktree(tmp_path.resolve())
    calls = []
    monkeypatch.setenv("EDITOR", "fixture-editor")
    monkeypatch.setattr(subprocess, "call", lambda args: calls.append(args) or 0)

    assert simba.config_cli.main(["edit", "--path", str(linked)]) == 0
    assert calls == [["fixture-editor", str(repo / ".simba" / "config.toml")]]
    assert not (linked / ".simba").exists()


def test_gitfile_checkout_is_independent_of_containing_repository(tmp_path):
    root = tmp_path.resolve()
    parent = root / "parent"
    parent.mkdir()
    _git(parent, "init", "--quiet")
    child = parent / "child"
    child.mkdir()
    _git(child, "init", "--quiet", f"--separate-git-dir={root / 'metadata'}")
    assert simba.git_roots.resolve(child) == simba.git_roots.GitRoots(child, child)


def test_qmd_prefers_primary_and_indexes_primary_once(tmp_path, monkeypatch):
    repo, linked = _worktree(tmp_path.resolve())
    config = tmp_path / "qmd.yml"
    config.write_text(
        f"collections:\n  shared:\n    path: {repo}\n  direct:\n    path: {linked}\n"
    )
    assert simba.search.qmd.collection_for(linked, config) == "shared"

    config.write_text(f"collections:\n  direct:\n    path: {linked}\n")
    assert simba.search.qmd.collection_for(linked, config) == "direct"

    config.unlink()
    monkeypatch.setattr(simba.search.qmd, "is_available", lambda: True)
    monkeypatch.setattr(simba.search.qmd_index, "eligible", lambda *_: True)
    monkeypatch.setattr(simba.search.qmd_index, "state_dir", lambda: tmp_path / "qmd")
    calls = []
    monkeypatch.setattr(
        simba.search.qmd_index, "_spawn", lambda *args: calls.append(args)
    )

    assert simba.search.qmd_index.schedule_index(linked, config)
    assert not simba.search.qmd_index.schedule_index(repo, config)
    cmd, cwd, _ = calls[0]
    assert cwd == repo
    assert cmd[cmd.index("add") + 1] == str(repo)


def test_linked_rag_labels_repository_collection(tmp_path, monkeypatch):
    repo, linked = _worktree(tmp_path.resolve())
    config = tmp_path / "qmd.yml"
    config.write_text(f"collections:\n  shared:\n    path: {repo}\n")
    monkeypatch.setattr(simba.search.qmd, "_config_file", lambda: config)
    monkeypatch.setattr(simba.search.qmd, "is_available", lambda: True)

    def search(query, *, max_results, collection):
        assert collection == "shared"
        return [{"path": "docs/fixture.md", "score": 0.9, "snippet": "shared fixture"}]

    monkeypatch.setattr(simba.search.qmd, "search", search)
    context = simba.search.rag_context.build_context(
        "explain the indexed fixture instructions", linked
    )
    assert "QMD collection: shared" in context
    assert "shared fixture" in context
    assert "active worktree" in context
