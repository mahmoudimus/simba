"""install commands register the simba-rlm MCP server via simba.mcp_install."""

from __future__ import annotations

import pathlib

import pytest

import simba.__main__ as cli
import simba.mcp_install


@pytest.fixture
def register_calls(monkeypatch) -> list[tuple[str, bool]]:
    calls: list[tuple[str, bool]] = []

    def _fake(runtime: str, *, remove: bool = False, runner=None) -> str:
        calls.append((runtime, remove))
        return "added"

    monkeypatch.setattr(simba.mcp_install, "register", _fake)
    return calls


@pytest.fixture
def claude_project(tmp_path: pathlib.Path, monkeypatch) -> pathlib.Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_install_skills", lambda d: 0)
    monkeypatch.setattr(cli, "_remove_skills", lambda d: 0)
    return tmp_path


@pytest.fixture
def codex_home(tmp_path: pathlib.Path, monkeypatch) -> pathlib.Path:
    home = tmp_path / "codex-home"
    monkeypatch.setenv("CODEX_HOME", str(home))
    monkeypatch.setattr(cli, "_install_codex_skills", lambda d: 0)
    monkeypatch.setattr(cli, "_remove_codex_skills", lambda d: 0)
    return home


def test_install_calls_register_claude(claude_project, register_calls, capsys) -> None:
    assert cli._cmd_install([]) == 0

    assert register_calls == [("claude", False)]
    assert "simba-rlm MCP (claude): added" in capsys.readouterr().out


def test_install_remove_calls_register_claude_with_remove(
    claude_project, register_calls
) -> None:
    assert cli._cmd_install(["--remove"]) == 0

    assert register_calls == [("claude", True)]


def test_codex_install_calls_register_codex(codex_home, register_calls, capsys) -> None:
    assert cli._cmd_codex_install([]) == 0

    assert register_calls == [("codex", False)]
    assert "simba-rlm MCP (codex): added" in capsys.readouterr().out


def test_codex_install_remove_calls_register_codex_with_remove(
    codex_home, register_calls
) -> None:
    assert cli._cmd_codex_install(["--remove"]) == 0

    assert register_calls == [("codex", True)]


def test_install_exit_code_survives_register_error(
    claude_project, monkeypatch, capsys
) -> None:
    def _boom(runtime: str, *, remove: bool = False, runner=None) -> str:
        raise RuntimeError("cli exploded")

    monkeypatch.setattr(simba.mcp_install, "register", _boom)

    assert cli._cmd_install([]) == 0
    assert "simba-rlm MCP (claude)" in capsys.readouterr().out


def test_codex_install_exit_code_survives_register_error(
    codex_home, monkeypatch, capsys
) -> None:
    def _boom(runtime: str, *, remove: bool = False, runner=None) -> str:
        raise RuntimeError("cli exploded")

    monkeypatch.setattr(simba.mcp_install, "register", _boom)

    assert cli._cmd_codex_install([]) == 0
    assert "simba-rlm MCP (codex)" in capsys.readouterr().out
