"""Register the ``simba-rlm`` MCP server with the Claude and Codex CLIs.

Policy mirrors ``simba.pi.install``: an existing ``simba-rlm`` entry that is
ours is left or removed; one with a different command is never touched.
All commands are argv lists (no shell).
"""

import pathlib
import re
import shutil
import subprocess
import sys

SERVER = "simba-rlm"
_ARGS = ["neuron", "run", "--root-dir", ".", "--rlm-only"]
_RUNTIMES = ("claude", "codex")


def server_command() -> list[str]:
    return [shutil.which("simba") or sys.argv[0], *_ARGS]


def _cli(runtime: str, *args: str) -> list[str]:
    return [runtime, "mcp", *args]


def _run(runner, argv: list[str]):
    try:
        return runner(argv, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return None


def _tokens(text: str) -> list[str]:
    return [t for t in re.split(r"[\s,\[\]\"'`]+", text) if t]


def _is_ours(output: str, command: list[str]) -> bool:
    """True when ``mcp get`` output shows our binary followed by our args."""
    toks = _tokens(output)
    want = _ARGS
    base = pathlib.Path(command[0]).name
    for i in range(len(toks) - len(want) + 1):
        if toks[i : i + len(want)] == want:
            return any(pathlib.Path(t).name == base for t in toks[max(0, i - 4) : i])
    return False


def register(
    runtime: str,
    *,
    remove: bool = False,
    runner=subprocess.run,
) -> str:
    """Add or remove ``simba-rlm`` for ``runtime`` ("claude" or "codex").

    Returns one of: added, unchanged, preserved, removed, absent,
    ``skipped: ...``, ``failed: ...``.
    """
    if runtime not in _RUNTIMES:
        return f"skipped: unknown runtime {runtime}"
    command = server_command()
    got = _run(runner, _cli(runtime, "get", SERVER))
    if got is None:
        return f"skipped: {runtime} not found"
    exists = got.returncode == 0
    ours = exists and _is_ours(f"{got.stdout or ''}\n{got.stderr or ''}", command)

    if remove:
        if not exists:
            return "absent"
        if not ours:
            return "preserved"
        rm = (
            _cli(runtime, "remove", "--scope", "user", SERVER)
            if runtime == "claude"
            else _cli(runtime, "remove", SERVER)
        )
        res = _run(runner, rm)
        if res is None or res.returncode != 0:
            return f"failed: {runtime} mcp remove"
        return "removed"

    if exists:
        return "unchanged" if ours else "preserved"
    add = (
        _cli(runtime, "add", "--scope", "user", SERVER, "--", *command)
        if runtime == "claude"
        else _cli(runtime, "add", SERVER, "--", *command)
    )
    res = _run(runner, add)
    if res is None or res.returncode != 0:
        return f"failed: {runtime} mcp add"
    return "added"
