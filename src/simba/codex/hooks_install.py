"""Manage Simba's user-level Codex hooks and guidance."""

from __future__ import annotations

import json
import os
import pathlib
import shlex
import shutil
import stat
import sys
import tempfile
import tomllib

_GUIDANCE_START = "<!-- BEGIN SIMBA:codex-memory -->"
_GUIDANCE_END = "<!-- END SIMBA:codex-memory -->"
_GUIDANCE = "\n".join(
    (
        _GUIDANCE_START,
        "## Simba memory",
        "",
        "Use the `simba-memory` skill when previous sessions, durable decisions, or "
        "recurring failures could change the answer. Start with Simba context already "
        "injected. Use the skill to find and verify source evidence and to save "
        "durable, verified project learnings when the task calls for it.",
        _GUIDANCE_END,
    )
)


def command_prefix() -> list[str]:
    """Use an absolute entry point, since a desktop hook may have a short PATH."""
    invoked = pathlib.Path(sys.argv[0])
    if invoked.name in {"simba", "simba.exe"} and invoked.is_file():
        return [str(invoked.absolute())]
    installed = shutil.which("simba")
    if installed:
        return [str(pathlib.Path(installed).absolute())]
    return [sys.executable, "-m", "simba"]


def _is_simba_hook(hook: dict, event: str) -> bool:
    if hook.get("type") != "command" or not isinstance(hook.get("command"), str):
        return False
    try:
        args = shlex.split(hook["command"])
    except ValueError:
        return False
    if not args:
        return False

    executable = pathlib.Path(args[0])
    if executable.name in {"simba", "simba.exe"} and (
        args[0] == executable.name or executable.is_absolute()
    ):
        args = args[1:]
    elif (
        executable.is_absolute()
        and executable.name.startswith(("python", "pypy"))
        and (args[1:3] == ["-m", "simba"])
    ):
        args = args[3:]
    else:
        return False
    return args in (["hook", event], ["hook", event, "--client", "codex"])


def load(path: pathlib.Path, events: dict) -> dict:
    """Read the hook file or reject an ambiguous structure before writing."""
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict) or not isinstance(data.get("hooks", {}), dict):
        raise ValueError("expected a hooks object")
    for event in events:
        groups = data.get("hooks", {}).get(event, [])
        if not isinstance(groups, list) or any(
            not isinstance(group, dict)
            or not isinstance(group.get("hooks"), list)
            or any(not isinstance(hook, dict) for hook in group["hooks"])
            for group in groups
        ):
            raise ValueError(f"invalid {event} hook groups")
    return data


def _merge_event(groups: list, default: dict, event: str, *, remove: bool) -> list:
    """Upgrade recognized commands in their original position and preserve matchers."""
    command = default["hooks"][0]["command"]
    found = False
    found_legacy_start = False
    merged = []
    for group in groups:
        commands = []
        for hook in group["hooks"]:
            if not _is_simba_hook(hook, event):
                commands.append(hook)
                continue
            found = True
            if not remove:
                commands.append({**hook, "command": command})
        if commands or not group["hooks"]:
            merged.append({**group, "hooks": commands})
        if (
            event == "SessionStart"
            and not remove
            and any(_is_simba_hook(hook, event) for hook in group["hooks"])
        ):
            found_legacy_start |= group.get("matcher") == "startup|resume|clear|compact"

    if not remove and not found:
        merged.append(default)
    elif found_legacy_start and not any(
        group.get("matcher") in (None, "", "fork", default.get("matcher"))
        and any(_is_simba_hook(hook, event) for hook in group["hooks"])
        for group in merged
    ):
        # Other tools may share the existing matcher. Add fork for Simba alone.
        merged.append({**default, "matcher": "fork"})
    return merged


def merge(data: dict, defaults: dict, *, remove: bool) -> dict:
    events = data.get("hooks", {}).copy()
    for event, groups in defaults.items():
        merged = _merge_event(events.get(event, []), groups[0], event, remove=remove)
        if merged:
            events[event] = merged
        elif events.get(event):
            events.pop(event)
    if not events and "hooks" not in data:
        return data
    return {**data, "hooks": events}


def save(path: pathlib.Path, data: dict) -> None:
    _save_text(path, json.dumps(data, indent=2) + "\n")


def sync_guidance(path: pathlib.Path, *, remove: bool) -> None:
    """Add, refresh, or remove only Simba's marked AGENTS.md section."""
    try:
        original = path.read_bytes().decode("utf-8")
    except FileNotFoundError:
        original = ""
    starts = original.count(_GUIDANCE_START)
    ends = original.count(_GUIDANCE_END)
    if starts == ends == 0:
        if not remove:
            _save_text(path, _GUIDANCE + "\n\n" + original)
        return
    if (
        starts != 1
        or ends != 1
        or original.index(_GUIDANCE_END) < original.index(_GUIDANCE_START)
    ):
        raise ValueError("expected one complete Simba guidance section")
    before, _, section = original.partition(_GUIDANCE_START)
    _, _, after = section.partition(_GUIDANCE_END)
    updated = before + (after.removeprefix("\n\n") if remove else _GUIDANCE + after)
    if updated != original:
        _save_text(path, updated)


def _save_text(path: pathlib.Path, content: str) -> None:
    # Replace atomically, following an existing user-owned symlink to its target.
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        mode = 0o600
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as file:
        temporary = pathlib.Path(file.name)
        try:
            file.write(content.encode("utf-8"))
            file.close()
            temporary.chmod(mode)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def duplicate_sources(cwd: pathlib.Path, defaults: dict) -> list[pathlib.Path]:
    """Find project layers that may dispatch an additional Simba hook."""
    import simba.git_roots

    cwd = cwd.resolve()
    roots = simba.git_roots.resolve(cwd)
    dirs = [cwd]
    if roots:
        dirs.extend(
            parent for parent in cwd.parents if parent.is_relative_to(roots.checkout)
        )
        dirs.extend(
            roots.repository / path.relative_to(roots.checkout) for path in dirs.copy()
        )

    duplicates = []
    for root in dict.fromkeys(dirs):
        for name in ("hooks.json", "config.toml"):
            source = root / ".codex" / name
            try:
                if name == "hooks.json":
                    data = load(source, defaults)
                else:
                    data = tomllib.loads(source.read_text())
                events = data.get("hooks", {})
                if any(
                    _is_simba_hook(hook, event)
                    for event in defaults
                    for group in events.get(event, [])
                    for hook in group["hooks"]
                ):
                    duplicates.append(source)
            except (OSError, ValueError, TypeError, AttributeError, KeyError):
                # A malformed file is Codex's concern. Never edit a project layer.
                continue
    return duplicates
