"""Tests for the orchestration MCP server and CLI dispatch."""

from __future__ import annotations

import asyncio

import simba.orchestration.__main__ as orchestration_cli
import simba.orchestration.agents as agents
import simba.orchestration.proxy as proxy
import simba.orchestration.server as server


def test_orchestration_server_exposes_tools(monkeypatch):
    names: list[str] = []

    def run(mcp):
        names.extend(tool.name for tool in asyncio.run(mcp.list_tools()))

    monkeypatch.setattr(agents, "register_sigchld_handler", lambda: None)
    monkeypatch.setattr(server.MCPServer, "run", run)
    server.run_server()
    assert set(names) == {
        "dispatch_agent",
        "agent_status_update",
        "agent_status_check",
        "reload_server",
    }


def test_orchestration_cli_run_dispatches_without_unbound_local(monkeypatch, tmp_path):
    captured: dict[str, object] = {}

    def fake_run_server(root_dir=None):
        captured["root_dir"] = root_dir

    monkeypatch.setattr(server, "run_server", fake_run_server)
    assert orchestration_cli.main(["run", "--root-dir", str(tmp_path)]) == 0
    assert captured["root_dir"] == tmp_path


def test_orchestration_cli_proxy_dispatches_without_unbound_local(
    monkeypatch, tmp_path
):
    captured: dict[str, object] = {}

    def fake_run_proxy(pid_file, root_dir):
        captured["pid_file"] = pid_file
        captured["root_dir"] = root_dir

    pid_file = tmp_path / "proxy.pid"
    monkeypatch.setattr(proxy, "run_proxy", fake_run_proxy)
    assert (
        orchestration_cli.main(
            ["proxy", "--root-dir", str(tmp_path), "--pid-file", str(pid_file)]
        )
        == 0
    )
    assert captured == {"pid_file": pid_file, "root_dir": tmp_path.resolve()}
