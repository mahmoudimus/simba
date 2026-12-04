"""Orchestrate SQLite project memory and QMD search into formatted context.

Ported from claude-turbo-search/hooks/rag-context-hook.sh.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import simba.config
import simba.db
import simba.git_roots
import simba.search.project_memory
import simba.search.qmd
import simba.search.qmd_index

if TYPE_CHECKING:
    import pathlib


def _search_cfg(cwd: pathlib.Path | None = None):
    import simba.search.config

    if cwd is not None:
        cwd = simba.db.find_repository_root(cwd) or cwd
    return simba.config.load("search", root=cwd)


_SKIP_PATTERNS = re.compile(
    r"^(/|yes|no|ok|thanks|hi|hello|hey|commit|push|pull|git )", re.IGNORECASE
)


def build_context(prompt: str, cwd: pathlib.Path) -> str:
    """Build a formatted context string from project memory and QMD search.

    Returns an empty string when the prompt is too short, matches a skip
    pattern, or no relevant context is found.  All external calls are wrapped
    so that failures never crash the hook.
    """
    # -- Guard checks -------------------------------------------------------
    cfg = _search_cfg(cwd)
    if len(prompt) < cfg.min_query_length:
        return ""
    if _SKIP_PATTERNS.search(prompt):
        return ""

    # -- Extract search terms -----------------------------------------------
    try:
        search_terms = simba.search.qmd.extract_search_terms(prompt)
    except Exception:
        return ""

    if not search_terms:
        return ""

    # -- Phase 1: Query SQLite project memory -------------------------------
    memory_context = ""
    try:
        if simba.db.get_db_path(cwd).exists():
            memory_context = simba.search.project_memory.get_context(
                search_terms, cfg.memory_token_budget, cwd=cwd
            )
    except Exception:
        memory_context = ""

    # -- Phase 2: Query QMD -------------------------------------------------
    # Only search the collection that indexes this project. qmd's index is
    # global, so an unscoped search returns other repositories' documents.
    code_context = ""
    try:
        available = simba.search.qmd.is_available()
        collection = simba.search.qmd.collection_for(cwd) if available else None
        if available and collection is None and cfg.qmd_auto_index:
            # Index this project in the background; later prompts can use it.
            simba.search.qmd_index.schedule_index(cwd)
        if collection:
            results = simba.search.qmd.search(
                search_terms, max_results=cfg.max_code_results, collection=collection
            )
            if results:
                lines: list[str] = []
                roots = simba.git_roots.resolve(cwd)
                if roots is not None and roots.checkout != roots.repository:
                    lines.append(
                        f"QMD collection: {collection}. Indexed snippets may reflect "
                        "the primary checkout. Read files in the active worktree "
                        "to verify branch-specific content."
                    )
                for entry in results:
                    lines.append(f"### {entry['path']} (relevance: {entry['score']})")
                    lines.append(f"```\n{entry['snippet']}\n```")
                code_context = "\n".join(lines)
    except Exception:
        code_context = ""

    # -- Phase 3: Combine and format ----------------------------------------
    if not memory_context and not code_context:
        return ""

    sections: list[str] = []
    if memory_context:
        sections.append(f"---\n# Memory Context\n{memory_context}")
    if code_context:
        sections.append(f"---\n# Code Context\n{code_context}")

    body = "\n\n".join(sections)
    return (
        '<relevant-context source="project-search">\n'
        "The following context was automatically retrieved based on your prompt.\n"
        "Use this to answer without reading additional files "
        "unless more detail is needed.\n"
        "\n"
        f"**Search terms:** {search_terms}\n"
        "\n"
        f"{body}\n"
        "</relevant-context>"
    )
