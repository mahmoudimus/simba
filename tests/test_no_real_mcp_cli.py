"""Default test fixture must keep install commands away from real MCP CLIs."""

from __future__ import annotations

import subprocess

import simba.__main__ as cli
import simba.mcp_install


def test_cmd_install_never_invokes_real_mcp_cli(
    tmp_path, monkeypatch, _stub_mcp_register
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    argv0: list[str] = []
    real_run = subprocess.run

    def _rec(argv, *a, **kw):
        argv0.append(str(argv[0]) if isinstance(argv, (list, tuple)) else str(argv))
        return real_run(["true"], *a, **kw)

    monkeypatch.setattr(subprocess, "run", _rec)
    cli._cmd_install([])
    assert not {"claude", "codex"} & set(argv0)
    assert _stub_mcp_register == [("claude", False)]
    assert simba.mcp_install.register("codex") == "skipped: test"
