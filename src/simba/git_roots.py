"""Resolve the active checkout and the checkout that owns repository state."""

from __future__ import annotations

import dataclasses
import subprocess
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pathlib


@dataclasses.dataclass(frozen=True)
class GitRoots:
    checkout: pathlib.Path
    repository: pathlib.Path


def resolve(path: pathlib.Path) -> GitRoots | None:
    """Find the nearest checkout and its primary worktree, if identifiable.

    Ordinary checkouts and conventional linked worktrees use filesystem
    metadata. A Git directory stored separately from its primary checkout
    needs an explicit core.worktree to map back to the primary checkout.
    """
    try:
        current = path.resolve()
        for checkout in (current, *current.parents):
            marker = checkout / ".git"
            if marker.is_dir():
                return GitRoots(checkout, checkout)
            if not marker.is_file():
                continue

            git_dir = _git_dir_from_file(marker)
            if git_dir is None or not git_dir.is_dir():
                return None
            return GitRoots(checkout, _primary_checkout(checkout, git_dir))
    except (OSError, RuntimeError, ValueError):
        return None
    return None


def _git_dir_from_file(marker: pathlib.Path) -> pathlib.Path | None:
    kind, _, target = marker.read_text(encoding="utf-8").partition(":")
    if kind != "gitdir" or not target.strip():
        return None
    return (marker.parent / target.strip()).resolve()


def _primary_checkout(checkout: pathlib.Path, git_dir: pathlib.Path) -> pathlib.Path:
    common_file = git_dir / "commondir"
    if common_file.is_file():
        common = (git_dir / common_file.read_text(encoding="utf-8").strip()).resolve()
    elif git_dir.parent.name == "worktrees":
        common = git_dir.parent.parent
    else:
        return checkout

    # A checkout containing the common .git directory is the usual case.
    if git_dir.parent == common / "worktrees" and common.name == ".git":
        return common.parent

    try:
        out = subprocess.run(
            [
                "git",
                "config",
                "--file",
                str(common / "config"),
                "--no-includes",
                "--null",
                "--path",
                "--get",
                "core.worktree",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return checkout
    # With an external Git directory Git's worktree list may report the
    # metadata directory itself. Validate an explicit checkout before sharing.
    if target := out.stdout.removesuffix("\0"):
        primary = (common / target).resolve()
        marker = primary / ".git"
        if marker.is_file() and _git_dir_from_file(marker) == common:
            return primary
    return checkout
