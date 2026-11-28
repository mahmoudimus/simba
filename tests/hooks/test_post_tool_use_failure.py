"""PostToolUseFailure routes through the PostToolUse failure-learning path."""

from __future__ import annotations

import json
import pathlib
from unittest import mock

import simba.hooks.post_tool_use as ptu

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _payload(error: str, **kw) -> dict:
    base = {"tool_name": "Bash", "error": error, "is_interrupt": False}
    base.update(kw)
    return base


def test_converts_exit_code_and_stderr():
    out = ptu.failure_to_response(_payload("Exit code 1\nls: /x: No such file"))
    assert out == {"stdout": "", "stderr": "ls: /x: No such file", "exit_code": 1}


def test_empty_output():
    assert ptu.failure_to_response(_payload("Exit code 2\n")) == {
        "stdout": "",
        "stderr": "",
        "exit_code": 2,
    }


def test_interrupt_ignored():
    assert ptu.failure_to_response(_payload("x", is_interrupt=True)) is None
    with mock.patch.object(ptu, "_store_failure_rule") as store:
        ptu.main_failure(
            {
                **_payload("Exit code 1\nError: boom", is_interrupt=True),
                "tool_input": {"command": "x"},
            }
        )
    store.assert_not_called()


def test_non_bash_ignored():
    assert (
        ptu.failure_to_response(_payload("Exit code 1\nerr", tool_name="Read")) is None
    )


def test_same_path_as_post_tool_use(tmp_path):
    cmd = "make build"
    err = "make: foo: command not found"
    inp = {"command": cmd}
    with (
        mock.patch.object(ptu, "_store_failure_rule") as via_failure,
        mock.patch.object(ptu.simba.search.activity_tracker, "log_activity"),
    ):
        out = ptu.main_failure(
            {
                **_payload(f"Exit code 2\n{err}"),
                "tool_input": inp,
                "cwd": str(tmp_path),
            }
        )
    assert json.loads(out)["hookSpecificOutput"]["hookEventName"] == (
        "PostToolUseFailure"
    )
    with (
        mock.patch.object(ptu, "_store_failure_rule") as via_post,
        mock.patch.object(ptu.simba.search.activity_tracker, "log_activity"),
    ):
        ptu.main(
            {
                "tool_name": "Bash",
                "tool_input": inp,
                "tool_response": {"stdout": "", "stderr": err, "exit_code": 2},
                "cwd": str(tmp_path),
            }
        )
    via_failure.assert_called_once()
    assert via_failure.call_args == via_post.call_args


def test_hooks_json_valid():
    data = json.loads((_REPO_ROOT / ".claude-plugin" / "hooks.json").read_text())
    entry = data["hooks"]["PostToolUseFailure"]
    assert entry[0]["command"] == "simba hook PostToolUseFailure"


def test_main_dispatch_routes_failure(monkeypatch, capsys, tmp_path):
    import io

    import simba.__main__ as cli

    called = []
    monkeypatch.setattr(ptu, "main_failure", lambda p: called.append(p) or "{}")
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(_payload("Exit code 1\n"))))
    assert cli._cmd_hook(["PostToolUseFailure"]) == 0
    assert called
