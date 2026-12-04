"""Install/refresh bundled skills into a target skills directory.

Replaces the old create-only, lowercase-`skill.md`-only copy loop (which never
updated an already-installed skill, so SKILL.md edits never reached
~/.claude/skills). ``sync_skills`` copies each skill's whole directory, detects
``SKILL.md`` (or legacy ``skill.md``), and rewrites only the files whose content
changed — so it's update-correct and idempotent.
"""

from __future__ import annotations

import importlib.resources
import os
import pathlib
import stat
import tempfile

_SKILL_MD_NAMES = ("SKILL.md", "skill.md")


def find_skill_md(skill_dir: pathlib.Path) -> pathlib.Path | None:
    """Return the skill's manifest (SKILL.md, or legacy skill.md), else None."""
    for name in _SKILL_MD_NAMES:
        candidate = skill_dir / name
        if candidate.is_file():
            return candidate
    return None


def _sync_dir(src: pathlib.Path, dest: pathlib.Path) -> bool:
    """Copy every file under src into dest, rewriting only changed ones.

    Returns True if anything was written (new or updated).
    """
    changed = False
    for path in sorted(src.rglob("*")):
        if path.is_dir():
            continue
        rel = path.relative_to(src)
        target = dest / rel
        data = path.read_bytes()
        if target.exists() and target.read_bytes() == data:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        changed = True
    return changed


def sync_skills(src_dir: pathlib.Path, dest_dir: pathlib.Path) -> tuple[int, int]:
    """Sync every skill (a dir containing SKILL.md) from src_dir into dest_dir.

    Returns ``(installed, updated)``: newly created skills vs. existing skills
    whose files changed. Unchanged skills are skipped (idempotent).
    """
    installed = updated = 0
    if not src_dir.is_dir():
        return (0, 0)
    for skill_dir in sorted(p for p in src_dir.iterdir() if p.is_dir()):
        if find_skill_md(skill_dir) is None:
            continue
        dest = dest_dir / skill_dir.name
        existed = dest.exists()
        if _sync_dir(skill_dir, dest):
            if existed:
                updated += 1
            else:
                installed += 1
    return (installed, updated)


def sync_guidance(path: pathlib.Path, *, remove: bool, host: str) -> None:
    """Add, refresh, or remove Simba's marked section in a host instructions file."""
    start = f"<!-- BEGIN SIMBA:{host}-memory -->"
    end = f"<!-- END SIMBA:{host}-memory -->"
    guidance = "\n".join(
        (
            start,
            "## Simba memory",
            "",
            "Use the `simba-memory` skill when previous sessions, durable decisions, "
            "or recurring failures could change the answer. Start with Simba context "
            "already injected. Use the skill to find and verify source evidence and "
            "to save durable, verified project learnings when the task calls for it.",
            end,
        )
    )
    try:
        original = path.read_bytes().decode("utf-8")
    except FileNotFoundError:
        original = ""
    starts = original.count(start)
    ends = original.count(end)
    if starts == ends == 0:
        if not remove:
            save_text(path, guidance + "\n\n" + original)
        return
    if starts != 1 or ends != 1 or original.index(end) < original.index(start):
        raise ValueError("expected one complete Simba guidance section")
    before, _, section = original.partition(start)
    _, _, after = section.partition(end)
    updated = before + (after.removeprefix("\n\n") if remove else guidance + after)
    if updated != original:
        save_text(path, updated)


def save_text(path: pathlib.Path, content: str) -> None:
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


MEMORY_SKILL = "simba-memory"


def sync_memory_skill(
    skills_dir: pathlib.Path, *, remove: bool = False
) -> tuple[int, int]:
    """Install the same packaged memory skill in any host's skill directory."""
    target = skills_dir / MEMORY_SKILL
    if remove:
        (target / "SKILL.md").unlink(missing_ok=True)
        if target.is_dir() and not any(target.iterdir()):
            target.rmdir()
        return (0, 0)
    source = importlib.resources.files("simba") / "skills" / MEMORY_SKILL
    existed = target.exists()
    if not _sync_dir(source, target):
        return (0, 0)
    return (0, 1) if existed else (1, 0)
