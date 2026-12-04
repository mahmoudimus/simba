"""install commands register the simba-rlm MCP server via simba.mcp_install."""

from __future__ import annotations

import json
import pathlib
import shlex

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


def test_claude_install_adds_memory_skill_without_replacing_hooks(
    tmp_path, monkeypatch, register_calls
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pathlib.Path, "home", lambda: tmp_path)
    root = tmp_path / ".claude"
    root.mkdir()
    settings = root / "settings.json"
    monkeypatch.setattr(cli, "_GLOBAL_SETTINGS", settings)
    existing = {"SessionStart": [{"hooks": [{"type": "command", "command": "other"}]}]}
    settings.write_text(json.dumps({"hooks": existing}))
    guidance = root / "CLAUDE.md"
    guidance.write_text("My instructions.\n")

    assert cli._cmd_install(["--global"]) == 0
    assert (root / "skills/simba-memory/SKILL.md").is_file()
    assert "simba-memory" in guidance.read_text()
    installed = json.loads(settings.read_text())
    assert installed["hooks"]["SessionStart"][0] == existing["SessionStart"][0]
    assert cli._cmd_install(["--global"]) == 0
    assert json.loads(settings.read_text()) == installed

    assert cli._cmd_install(["--global", "--remove"]) == 0
    assert json.loads(settings.read_text())["hooks"] == existing
    assert guidance.read_text() == "My instructions.\n"
    assert not (root / "skills/simba-memory").exists()


def test_pi_install_adds_only_shared_memory_skill(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_pi_agent_home", lambda: tmp_path)
    guidance = tmp_path / "AGENTS.md"
    guidance.write_text("My Pi instructions.\n")
    other = tmp_path / "skills/other/SKILL.md"
    other.parent.mkdir(parents=True)
    other.write_text("Other skill")

    assert cli._cmd_pi_install([]) == 0
    skill = tmp_path / "skills/simba-memory/SKILL.md"
    assert skill.is_file()
    assert "simba-memory" in guidance.read_text()
    installed = guidance.read_bytes()
    assert cli._cmd_pi_install([]) == 0
    assert guidance.read_bytes() == installed

    assert cli._cmd_pi_install(["--remove"]) == 0
    assert not skill.exists()
    assert other.read_text() == "Other skill"
    assert guidance.read_text() == "My Pi instructions.\n"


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


def test_codex_installer_manages_only_simba_guidance(codex_home, register_calls):
    codex_home.mkdir()
    path = codex_home / "AGENTS.md"
    original = b"# My rules\r\n\r\nLeave this text as written."
    path.write_bytes(original)

    assert cli._cmd_codex_install([]) == 0
    installed = path.read_bytes()
    assert installed.endswith(original)
    assert b"Use the `simba-memory` skill" in installed
    assert cli._cmd_codex_install([]) == 0
    assert path.read_bytes() == installed

    assert cli._cmd_codex_install(["--remove"]) == 0
    assert path.read_bytes() == original


def test_codex_install_preserves_incomplete_guidance(codex_home, register_calls):
    codex_home.mkdir()
    path = codex_home / "AGENTS.md"
    original = "<!-- BEGIN SIMBA:codex-memory -->\nUser text\n"
    path.write_text(original)

    assert cli._cmd_codex_install([]) == 1
    assert path.read_text() == original
    assert register_calls == []


def test_codex_install_merges_and_removes_only_simba_hooks(
    codex_home, register_calls, monkeypatch, tmp_path, capsys
) -> None:
    codex_home.mkdir()
    hooks_path = codex_home / "hooks.json"
    external = {"type": "command", "command": "other-tool"}
    wrapper = {"type": "command", "command": "wrapper simba hook SessionStart"}
    legacy = {"type": "command", "command": "simba hook SessionStart", "timeout": 22}
    hooks_path.write_text(
        json.dumps(
            {
                "customSetting": True,
                "hooks": {
                    "SessionStart": [
                        {
                            "matcher": "startup|resume|clear|compact",
                            "hooks": [external, legacy, wrapper],
                        }
                    ]
                },
            }
        )
    )
    hooks_dir = tmp_path / ".codex"
    hooks_dir.mkdir()
    project_hooks = hooks_dir / "hooks.json"
    project_contents = json.dumps({"hooks": {"SessionStart": [{"hooks": [legacy]}]}})
    project_hooks.write_text(project_contents)
    monkeypatch.chdir(tmp_path)
    launched = tmp_path / "tools with spaces" / "simba"
    launched.parent.mkdir()
    launched.touch()
    monkeypatch.setattr(cli.sys, "argv", [str(launched)])
    config_path = codex_home / "config.toml"
    config_path.write_text("[features]\nhooks = true\nother_flag = true\n")

    assert cli._cmd_codex_install([]) == 0
    installed = json.loads(hooks_path.read_text())
    start = installed["hooks"]["SessionStart"][0]
    assert start["matcher"] == "startup|resume|clear|compact"
    assert start["hooks"][0] == external
    assert start["hooks"][2] == wrapper
    assert start["hooks"][1]["timeout"] == 22
    assert shlex.split(start["hooks"][1]["command"]) == [
        str(launched),
        "hook",
        "SessionStart",
        "--client",
        "codex",
    ]
    assert installed["hooks"]["SessionStart"][1]["matcher"] == "fork"
    assert list(installed["hooks"]) == list(cli._CODEX_HOOK_EVENTS)
    assert installed["customSetting"] is True
    assert project_hooks.read_text() == project_contents
    assert "duplicate" in capsys.readouterr().out.lower()
    snapshot = hooks_path.read_bytes()
    assert cli._cmd_codex_install([]) == 0
    assert hooks_path.read_bytes() == snapshot

    assert cli._cmd_codex_install(["--remove"]) == 0
    assert json.loads(hooks_path.read_text()) == {
        "customSetting": True,
        "hooks": {
            "SessionStart": [
                {
                    "matcher": "startup|resume|clear|compact",
                    "hooks": [external, wrapper],
                }
            ]
        },
    }
    assert config_path.read_text() == "[features]\nhooks = true\nother_flag = true\n"


@pytest.mark.parametrize("payload", ["{invalid", '{"hooks": {"Stop": true}}'])
def test_codex_install_preserves_invalid_hooks_file(
    codex_home, register_calls, payload
) -> None:
    codex_home.mkdir()
    hooks_path = codex_home / "hooks.json"
    hooks_path.write_text(payload)

    assert cli._cmd_codex_install([]) == 1
    assert cli._cmd_codex_install(["--remove"]) == 1
    assert hooks_path.read_text() == payload
    assert not (codex_home / "config.toml").exists()
    assert register_calls == []


def test_codex_install_preserves_invalid_config(codex_home, register_calls) -> None:
    codex_home.mkdir()
    config_path = codex_home / "config.toml"
    config_path.write_text("[features\n")

    assert cli._cmd_codex_install([]) == 1
    assert config_path.read_text() == "[features\n"
    assert not (codex_home / "hooks.json").exists()
    assert register_calls == []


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
