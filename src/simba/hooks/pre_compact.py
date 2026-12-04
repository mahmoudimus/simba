"""PreCompact hook — export transcript as JSONL + markdown.

Reads stdin JSON with session_id and transcript_path, parses the
transcript into markdown, writes to ~/.claude/transcripts/{sessionId}/,
and creates metadata for later learning extraction.

2026-07-17 incident: the daemon runs this hook IN-PROCESS (POST
/hook/pre_compact), and the export used to ``read_text()`` the whole
transcript. Claude Code transcripts run 10-25MB+, several sessions compact
concurrently and repeatedly, and ``read_text()`` decodes the whole file into
one string WHILE HOLDING THE GIL, then ``.strip()`` copies it again, then
``.split("\\n")`` explodes it into tens of thousands of line strings —
several transient full-file copies per firing, several firings in flight at
once. RSS ballooned to 13GB peak within 30-60s of every boot, the RSS
watchdog restarted the daemon, sessions re-fired their hooks, repeat (a
~5-minute crash loop). The export now (1) streams line-by-line instead of
slurping, (2) skips re-exporting an unchanged transcript, (3) skips
transcripts over ``hooks.pre_compact_max_transcript_mb``, and (4) single
flights concurrent exports for the same session.
"""

from __future__ import annotations

import contextlib
import json
import logging
import pathlib
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import typing

import simba.config
import simba.guardian.signal_flag
import simba.hooks._memory_client
from simba.harness.core import CanonicalResult

logger = logging.getLogger("simba.hooks.pre_compact")

# /compact focus double duty: Claude Code's PreCompact hook receives the
# `/compact <text>` argument as `custom_instructions` on stdin (empty/absent
# for auto-compact). This is the only boundary that ever sees it -- SessionStart
# does NOT receive custom_instructions -- so it's persisted here (as
# "compactFocus" in the session's exported metadata.json, see _export_transcript)
# for SessionStart(source="compact") to read back and rank the compact-relay
# arc block (hooks/session_start.py's _compact_relay_arc_block), and
# forwarded to the detached distiller as --focus (transcripts/distill.py) for
# the over-cap path. Truncated here, once, so both consumers see the same
# bounded string. Module-level budget constant (like distill.py's role-aware
# budgets), not a `simba config` knob -- an internal truncation limit, not a
# behavior lever.
_FOCUS_MAX_CHARS = 300

# Single-flight guard (part 4): two concurrent POST /hook/pre_compact for the
# SAME session_id must not both run the export — the daemon dispatches each
# hook call on a threadpool thread (see memory/routes.py::run_hook), so this
# is a plain in-process lock, not an asyncio primitive. Different sessions
# still export concurrently; that's fine (they touch different session_dirs).
_INFLIGHT_LOCK = threading.Lock()
_INFLIGHT_SESSIONS: set[str] = set()


def _try_acquire_export_slot(session_id: str) -> bool:
    with _INFLIGHT_LOCK:
        if session_id in _INFLIGHT_SESSIONS:
            return False
        _INFLIGHT_SESSIONS.add(session_id)
        return True


def _release_export_slot(session_id: str) -> None:
    with _INFLIGHT_LOCK:
        _INFLIGHT_SESSIONS.discard(session_id)


def _hooks_cfg():
    import simba.hooks.config  # registers the "hooks" section

    return simba.config.load("hooks")


class _TranscriptScan:
    """Mutable accumulator for session_id/cwd/msg_count during a transcript
    scan — shared state between ``_iter_message_blocks`` and its two
    callers (the legacy list-based parser and the streaming writer)."""

    __slots__ = ("cwd", "msg_count", "session_id")

    def __init__(self) -> None:
        self.session_id = ""
        self.cwd = ""
        self.msg_count = 0


# Codex injects these as user-role input_text items; they are instructions and
# environment, not something the user said.
_CODEX_INJECTED_PREFIXES = (
    "<environment_context",
    "<user_instructions",
    "<permissions",
    "# AGENTS.md instructions",
)


def _codex_entry_to_block(payload: object) -> str | None:
    """Markdown block for a Codex rollout ``response_item``, or None.

    Codex rollouts put messages under ``payload`` with ``input_text`` /
    ``output_text`` content items. Codex's full reasoning is encrypted, but
    many reasoning items carry readable summaries; those become a
    ``<reasoning-summary>`` block, which extraction keeps (unlike Claude's
    and pi's long ``<thinking>`` traces). ``developer`` messages (system
    instructions), tool calls and telemetry are skipped.
    """
    if not isinstance(payload, dict):
        return None
    if payload.get("type") == "reasoning":
        summary = "\n".join(
            item["text"]
            for item in payload.get("summary") or []
            if isinstance(item, dict)
            and isinstance(item.get("text"), str)
            and item["text"].strip()
        )
        if not summary:
            return None
        return (
            f"<assistant>\n<reasoning-summary>\n{summary}\n"
            "</reasoning-summary>\n</assistant>"
        )
    if payload.get("type") != "message":
        return None
    role = payload.get("role")
    if role not in {"user", "assistant"}:
        return None
    parts: list[str] = []
    for item in payload.get("content") or []:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        if role == "user" and text.lstrip().startswith(_CODEX_INJECTED_PREFIXES):
            continue
        parts.append(text)
    body = "\n".join(parts)
    if not body:
        return None
    if role == "user":
        return f"<user>\n{body}\n</user>"
    return f"<assistant>\n<response>\n{body}\n</response>\n</assistant>"


def _entry_to_block(entry: dict) -> str | None:
    """Build one markdown message block for a decoded transcript entry, or
    None if the entry doesn't contribute a message (tool results, unknown
    roles, blank content, ...). Shared by the legacy list-based parser and
    the streaming writer so both produce byte-identical output.
    """
    if entry.get("type") == "response_item":
        return _codex_entry_to_block(entry.get("payload"))
    message = entry.get("message", {})
    if not isinstance(message, dict):
        # Check for top-level content/text
        if "toolUseResult" in entry:
            return None
        text = entry.get("text") or entry.get("content")
        if text and isinstance(text, str):
            return f"<user>\n{text}\n</user>"
        return None

    role = message.get("role", "")
    content = message.get("content", "")

    if role == "user":
        if isinstance(content, str):
            user_text = content
        elif isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    val = item.get("text", "") or item.get("content", "")
                    if isinstance(val, str):
                        parts.append(val)
                elif isinstance(item, str):
                    parts.append(item)
            user_text = "\n".join(p for p in parts if p)
        else:
            return None
        if user_text:
            return f"<user>\n{user_text}\n</user>"
        return None

    if role == "assistant":
        thinking_parts: list[str] = []
        response_parts: list[str] = []

        if isinstance(content, str):
            response_parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "thinking":
                    thinking_parts.append(item.get("thinking", ""))
                elif item.get("type") == "text":
                    response_parts.append(item.get("text", ""))

        # Also check top-level thinking field
        if entry.get("thinking"):
            thinking_parts.append(entry["thinking"])

        assistant_block = "<assistant>\n"
        if thinking_parts:
            thinking_text = "\n".join(t for t in thinking_parts if t)
            assistant_block += f"<thinking>\n{thinking_text}\n</thinking>\n"
        response_text = "\n".join(r for r in response_parts if r)
        if response_text:
            assistant_block += f"<response>\n{response_text}\n</response>\n"
        assistant_block += "</assistant>"
        return assistant_block

    return None


def _iter_message_blocks(
    lines: typing.Iterable[str], scan: _TranscriptScan
) -> typing.Iterator[str]:
    """Yield one markdown block per transcript entry, updating *scan* in
    place. Single pass over *lines* — works identically whether *lines* is
    an in-memory list (the legacy ``_parse_transcript_to_markdown`` callers)
    or a line-by-line file iterator (the streaming export path), since both
    are plain iterables of str.
    """
    for line in lines:
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue

        if not scan.session_id:
            scan.session_id = entry.get("session_id", "")
        if not scan.cwd:
            scan.cwd = entry.get("cwd", "")

        block = _entry_to_block(entry)
        if block is None:
            continue
        scan.msg_count += 1
        yield block


def _parse_transcript_to_markdown(lines: list[str]) -> tuple[str, int]:
    """Parse JSONL transcript lines into markdown. Returns (md, msg_count).

    Kept for callers that already hold the transcript in memory (e.g. unit
    tests exercising a handful of lines). The production export path uses
    ``_stream_transcript_to_markdown`` instead, which shares
    ``_iter_message_blocks``/``_entry_to_block`` with this function so the
    two produce byte-identical output without ever materializing the whole
    file — or the whole resulting markdown — in memory.
    """
    scan = _TranscriptScan()
    messages = list(_iter_message_blocks(lines, scan))

    # Build final markdown
    md_parts = [
        "<session-transcript>",
        "<metadata>",
        f"  <session-id>{scan.session_id}</session-id>",
        f"  <project-path>{scan.cwd}</project-path>",
        "</metadata>",
        "",
    ]
    md_parts.extend(messages)
    md_parts.append("</session-transcript>")
    return "\n\n".join(md_parts), scan.msg_count


def _stream_transcript_to_markdown(
    transcript_path: pathlib.Path, dest_md: pathlib.Path
) -> tuple[str, str, int]:
    """Stream *transcript_path* straight into *dest_md* as markdown.

    Single pass, line-by-line: each message block is written to a scratch
    file as soon as it's parsed, so peak memory is bounded by one
    line/block, not the transcript or the resulting markdown. The header
    (session-id/project-path) is only known once the pass completes, so it's
    written to *dest_md* first, followed by a streamed copy of the scratch
    file's content — never a full in-memory join of the whole document.
    Shares ``_iter_message_blocks``/``_entry_to_block`` with
    ``_parse_transcript_to_markdown`` (byte-for-byte identical output).

    Returns (session_id, cwd, msg_count) as parsed from the transcript.
    """
    scan = _TranscriptScan()
    tail = "</session-transcript>"

    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as scratch:
        first = True
        with transcript_path.open(encoding="utf-8", errors="replace") as fh:
            for block in _iter_message_blocks(fh, scan):
                if not first:
                    scratch.write("\n\n")
                scratch.write(block)
                first = False
        if not first:
            scratch.write("\n\n")
        scratch.write(tail)
        scratch.seek(0)

        header = (
            "<session-transcript>\n\n"
            "<metadata>\n\n"
            f"  <session-id>{scan.session_id}</session-id>\n\n"
            f"  <project-path>{scan.cwd}</project-path>\n\n"
            "</metadata>\n\n"
        )
        with dest_md.open("w", encoding="utf-8") as out:
            out.write(header)
            out.write("\n\n")
            shutil.copyfileobj(scratch, out)

    return scan.session_id, scan.cwd, scan.msg_count


def _maybe_dispatch_rlm_digest(session_id: str, cwd: str, msg_count: int) -> None:
    """Opt-in: dispatch the autonomous RLM engine to digest this transcript.

    No-op unless rlm.engine != 'claude'. Rate-limited by msg_count and deduped
    via rlm_jobs. The engine runs detached, so this never blocks the hook.
    """
    import simba.config
    import simba.rlm.config  # registers the "rlm" section
    import simba.rlm.engine
    import simba.rlm.jobs
    import simba.rlm.recall

    cfg = simba.config.load("rlm", root=simba.rlm.recall.config_root(cwd))
    engine = simba.rlm.engine.get_engine(cfg)
    if engine is None:
        return
    if msg_count < cfg.engine_min_new_exchanges:
        return
    project = cwd or str(pathlib.Path.cwd())
    if not simba.rlm.jobs.claim(session_id, project, cfg.engine):
        return
    engine.digest(session_id, "", cwd=project)


def _maybe_consolidate_episodes(cwd: str) -> None:
    """Opt-in: roll eligible past sessions into EPISODE memories (detached).

    No-op unless episodes.auto_on_precompact and an RLM engine is configured.
    Consolidates *eligible* sessions (>= min_memories, no EPISODE yet) for this
    project — naturally deferring the just-ended session until its memories land.
    """
    import simba.config
    import simba.episodes.config  # registers the "episodes" section
    import simba.episodes.consolidate

    ecfg = simba.config.load("episodes")
    if not ecfg.enabled or not ecfg.auto_on_precompact:
        return
    simba.episodes.consolidate.consolidate_eligible(
        cwd or str(pathlib.Path.cwd()), ecfg=ecfg
    )


def _spawn_distiller_detached(
    session_id: str, transcript_path: pathlib.Path, cwd_str: str, focus: str = ""
) -> bool:
    """Spawn ``simba transcript distill`` DETACHED for a transcript over
    ``hooks.pre_compact_max_transcript_mb`` -- a bounded replacement for the
    blind skip in ``_export_transcript`` (see ``hooks.pre_compact_distill_enabled``
    in ``hooks/config.py`` and ``transcripts/distill.py``'s module docstring
    for the full incident/rationale).

    This runs IN the daemon process (same GIL as every other request), so it
    does strictly: a marker check (cheap -- one small JSON file) and a
    ``Popen``. It must NEVER parse the transcript itself -- that single-pass
    scan happens entirely inside the detached subprocess. stdout/stderr go to
    an append-mode ``distill.log`` under the session export dir (never
    ``DEVNULL`` -- mirrors ``session_start.py``'s daemon-log rationale: a
    crashed distiller must leave a trace).

    *focus* is the already-truncated ``/compact`` focus text (see
    ``_FOCUS_MAX_CHARS``), forwarded as ``--focus`` when non-empty so the
    distilled transcript's failure-arc listing is ordered by relevance to it
    (``transcripts/distill.py``) -- "" omits the flag entirely, giving today's
    unfocused ordering.

    Returns True iff the subprocess was actually spawned (marker-match skip,
    an I/O setup failure, or a Popen failure all return False) -- callers use
    this to decide whether a compact-relay ``systemMessage`` is warranted.
    """
    import simba.transcripts
    import simba.transcripts.distill as distill

    session_dir = simba.transcripts.default_transcripts_dir() / session_id
    try:
        src_size = transcript_path.stat().st_size
    except OSError:
        return False
    if distill.marker_matches(session_dir, transcript_path, src_size):
        logger.debug(
            "[pre-compact] distill marker already matches for %s; skipping spawn",
            transcript_path,
        )
        return False

    try:
        session_dir.mkdir(parents=True, exist_ok=True)
        log_file = open(session_dir / "distill.log", "a")  # noqa: SIM115 -- closed below
    except OSError:
        return False
    spawned = False
    argv = [
        sys.executable,
        "-m",
        "simba",
        "transcript",
        "distill",
        str(transcript_path),
        "--session-id",
        session_id,
        "--out",
        str(session_dir),
        "--project-path",
        cwd_str,
    ]
    if focus:
        argv.extend(["--focus", focus])
    try:
        subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=log_file,
            start_new_session=True,
        )
        spawned = True
    except OSError:
        logger.warning(
            "[pre-compact] failed to spawn distiller for %s", transcript_path
        )
    finally:
        log_file.close()
    return spawned


def _export_transcript(
    session_id: str,
    transcript_path: pathlib.Path,
    cwd_str: str,
    custom_instructions: str = "",
    source: str | None = None,
    queued: bool = False,
) -> tuple[int | None, str]:
    """Export transcript.jsonl/.md/metadata.json for one PreCompact firing.

    Returns ``(msg_count, system_message)``. ``msg_count`` is None if the
    export was skipped — the transcript is unchanged since the last export
    (idempotent re-compaction), over ``hooks.pre_compact_max_transcript_mb``,
    or an I/O error occurred. Fail-soft either way: callers still return
    their normal hook result. ``system_message`` is a terse one-line note for
    the human (compact relay leg A) -- "" unless something actually happened
    (a real export, or an over-cap distiller spawn); a skipped/idempotent/
    errored export never gets one.

    *custom_instructions* is the already-truncated ``/compact`` focus text
    (see ``_FOCUS_MAX_CHARS``) -- "" for auto-compact/no focus. It is
    persisted into the written metadata (as ``compactFocus``, key omitted
    entirely when ""), and forwarded to the over-cap detached distiller spawn.
    """
    cfg = _hooks_cfg()

    try:
        src_size = transcript_path.stat().st_size
    except OSError:
        return None, ""

    cap_mb = cfg.pre_compact_max_transcript_mb
    if cap_mb and src_size > cap_mb * 1_000_000:
        logger.warning(
            "[pre-compact] transcript %s is %.1fMB, over "
            "hooks.pre_compact_max_transcript_mb=%.1fMB; skipping export",
            transcript_path,
            src_size / 1_000_000,
            cap_mb,
        )
        system_message = ""
        if cfg.pre_compact_distill_enabled:
            with contextlib.suppress(Exception):
                if _spawn_distiller_detached(
                    session_id, transcript_path, cwd_str, custom_instructions
                ):
                    system_message = (
                        f"simba: transcript {src_size / 1_000_000:.1f}MB over cap "
                        "-> distiller spawned"
                    )
        return None, system_message

    transcripts_dir = pathlib.Path.home() / ".claude" / "transcripts"
    session_dir = transcripts_dir / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    dest_jsonl = session_dir / "transcript.jsonl"
    dest_md = session_dir / "transcript.md"

    if dest_jsonl.exists():
        try:
            unchanged = dest_jsonl.stat().st_size == src_size
        except OSError:
            unchanged = False
        if unchanged:
            logger.debug(
                "[pre-compact] transcript %s unchanged since last export "
                "(%d bytes); skipping re-export",
                transcript_path,
                src_size,
            )
            return None, ""

    # 1. Copy original JSONL (kernel copy, no decode — safe at any size).
    with contextlib.suppress(OSError):
        shutil.copy2(transcript_path, dest_jsonl)

    # 2. Stream-parse into markdown (bounded memory — see
    #    _stream_transcript_to_markdown's docstring for why).
    try:
        _session_id_in_transcript, _cwd_in_transcript, msg_count = (
            _stream_transcript_to_markdown(transcript_path, dest_md)
        )
    except OSError:
        return None, ""

    # 3. Write metadata
    metadata = {
        "session_id": session_id,
        "project_path": cwd_str,
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "transcript_path": str(dest_md),
        "daemon_url": simba.hooks._memory_client.daemon_url(),
        # Queued exports belong to the background extraction worker; it sets
        # them back to pending if extraction fails.
        "status": "queued_extraction" if queued else "pending_extraction",
    }
    if source:
        metadata["source"] = source
    if custom_instructions:
        metadata["compactFocus"] = custom_instructions
    metadata_path = session_dir / "metadata.json"
    with contextlib.suppress(OSError):
        metadata_path.write_text(json.dumps(metadata, indent=2))

    # 4. Symlink latest
    latest = transcripts_dir / "latest.json"
    try:
        latest.unlink(missing_ok=True)
        latest.symlink_to(metadata_path)
    except OSError:
        pass

    # Log to stderr
    print(f"[pre-compact] Exported transcript ({msg_count} messages)", file=sys.stderr)
    print(f"[pre-compact] Transcript: {dest_md}", file=sys.stderr)

    system_message = f"simba: exported {msg_count} messages -> {session_dir}"
    return msg_count, system_message


_CLIENT_SOURCES = {"claude-code": "claude", "codex": "codex", "pi": "pi"}


def _export_source() -> str | None:
    """The host whose transcript is being exported (claude, codex or pi)."""
    import simba.harness.client as client

    name = client.get_origin_client() or client.detect_client(default="")
    return _CLIENT_SOURCES.get(name)


def _auto_extract_enabled() -> bool:
    try:
        import simba.transcripts.llm_extract as _llm

        return bool(_llm._cfg().auto_extract)
    except Exception:
        return False


# Exports caused by Billion Context; their learnings come from bili's summaries.
_BILI_TRIGGERS = frozenset({"bili_fold", "context_compress"})

# Export triggers that are not a context loss (see run()).
_CHECKPOINT_TRIGGERS = frozenset({"checkpoint", "shutdown"})


def run(hook_input: dict) -> CanonicalResult:
    """Run the PreCompact hook pipeline. Returns a CanonicalResult."""
    session_id = hook_input.get("session_id") or hook_input.get("sessionId") or ""
    transcript_path_str = (
        hook_input.get("transcript_path") or hook_input.get("transcriptPath") or ""
    )
    cwd_str = hook_input.get("cwd", "")
    # /compact <text> -- Claude Code's ONLY delivery point for the focus text
    # ("" for auto-compact/no focus). Truncated once here so every downstream
    # consumer (metadata persistence, the detached distiller's --focus) sees
    # the same bounded string.
    custom_instructions = (
        hook_input.get("custom_instructions")
        or hook_input.get("customInstructions")
        or ""
    )
    if custom_instructions:
        custom_instructions = custom_instructions.strip()[:_FOCUS_MAX_CHARS]

    # Reset the rules-signal flag (spec 25): the model loses context across a
    # compaction, so the next prompt must re-inject the CORE block. Fail-soft.
    # A checkpoint export (pi: transcript growth or session shutdown) leaves the
    # model's context intact, so it keeps the flag.
    if session_id and hook_input.get("trigger") not in _CHECKPOINT_TRIGGERS:
        with contextlib.suppress(Exception):
            simba.guardian.signal_flag.reset_signal(session_id)

    if not session_id or not transcript_path_str:
        return CanonicalResult(suppress_output=True)

    transcript_path = pathlib.Path(transcript_path_str)
    if not transcript_path.exists():
        return CanonicalResult(suppress_output=True)

    if not _try_acquire_export_slot(session_id):
        # Another thread is already exporting this same session (the daemon
        # dispatches concurrent /hook/pre_compact calls on a threadpool) —
        # never run two exports for one session_id at once.
        logger.debug(
            "[pre-compact] export already in flight for session=%s; skipping",
            session_id,
        )
        return CanonicalResult(suppress_output=True)
    try:
        source = (
            hook_input.get("source")
            if hook_input.get("source") in _CLIENT_SOURCES.values()
            else _export_source()
        )
        # A bili fold or compress is extracted from bili's own summaries
        # (integrations/billion_context.py), not by re-reading the transcript.
        queued = (
            bool(source)
            and _auto_extract_enabled()
            and hook_input.get("trigger") not in _BILI_TRIGGERS
        )
        msg_count, system_message = _export_transcript(
            session_id, transcript_path, cwd_str, custom_instructions, source, queued
        )
    finally:
        _release_export_slot(session_id)

    # 4b. Background extraction: one worker, one model call at a time
    #     (transcripts/llm_extract.py). Never blocks the hook.
    if msg_count is not None and queued:
        with contextlib.suppress(Exception):
            import simba.transcripts.llm_extract as _llm

            _llm.enqueue(session_id)
            _llm.spawn_worker()

    # 5/6. Opt-in helpers — only when the export actually ran (msg_count is
    #      not None) and the payload carried a cwd. A skipped export (cap,
    #      idempotent unchanged-size, single-flight, or I/O error) has no
    #      fresh msg_count to rate-limit on, and — for the idempotent/
    #      single-flight cases — there's nothing new to digest/consolidate
    #      anyway (or another in-flight call already will). Both helpers
    #      fall back to str(Path.cwd()) on an empty cwd, which inside the
    #      daemon would digest/consolidate against the wrong project.
    if msg_count is not None and cwd_str:
        # 5. Autonomous RLM digest (opt-in via rlm.engine; detached, never blocks)
        with contextlib.suppress(Exception):
            _maybe_dispatch_rlm_digest(session_id, cwd_str, msg_count)

        # 6. Episodic consolidation (opt-in via episodes.auto_on_precompact; detached)
        with contextlib.suppress(Exception):
            _maybe_consolidate_episodes(cwd_str)

    return CanonicalResult(suppress_output=True, system_message=system_message)


def main(hook_input: dict) -> str:
    """Run the PreCompact hook and render the Claude/Codex envelope."""
    import simba.harness.adapters.claude as claude

    return claude.render("PreCompact", run(hook_input))
