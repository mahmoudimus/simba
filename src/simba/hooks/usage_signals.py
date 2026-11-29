"""Per-turn / per-session usage-signal capture (spec 33 Phase 1).

The audit found the ledger's ``use``/``noise`` counters had NO writer — the one
signal decay needs to mean anything. This module supplies the hook-side half:
``UserPromptSubmit`` records what was injected this turn (id + the memory's
distinctive terms), ``Stop`` checks the response for term overlap (citation ⇒
``use``) and sweeps repeat-injected-never-used ids (⇒ ``noise``), and a fired
``PreToolUse`` rule gate counts as a use directly.

Two session-scoped tempfiles (the guardian-flag pattern — no daemon/DB):
  ``claude-usage-turn-<sid>.json``    ``[{"id", "terms"}]``       (per turn)
  ``claude-usage-session-<sid>.json`` ``{"counts","used","noised"}`` (session)

Citation detection is DETERMINISTIC (no LLM): distinctive terms come from the
entropy-terms machinery (identifier shape + general-English rarity), matched
whole-token in the response — evidence the memory was consumed, not merely
on-topic. Everything fail-softs; callers gate on
``hooks.usage_signals_enabled`` (default off → byte-identical to today).
"""

from __future__ import annotations

import contextlib
import json
import pathlib
import tempfile

import simba.hooks._tail
import simba.memory.entropy_terms as entropy_terms

# Module-level so tests can monkeypatch to a tmp_path (mirrors signal_flag).
_TMP_DIR = pathlib.Path(tempfile.gettempdir())
_TURN_PREFIX = "claude-usage-turn-"
_SESSION_PREFIX = "claude-usage-session-"
_MAX_TERMS = 6
# Fallback cap for extract_last_assistant_text when a caller doesn't pass an
# explicit cap_bytes (mirrors hooks.stop_tail_mb's default of 16.0 MB; the
# real production caller, UserPromptSubmit, always passes the configured
# value -- this default only covers direct/test callers).
_DEFAULT_TAIL_CAP_BYTES = 16_000_000


def _safe(session_id: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in session_id)


def turn_path(session_id: str) -> pathlib.Path:
    """Per-turn record path (overwritten each prompt, consumed at Stop)."""
    return _TMP_DIR / f"{_TURN_PREFIX}{_safe(session_id)}.json"


def session_path(session_id: str) -> pathlib.Path:
    """Per-session accumulator path (inject counts, used/noised sets)."""
    return _TMP_DIR / f"{_SESSION_PREFIX}{_safe(session_id)}.json"


def distinctive_terms(text: str, *, limit: int = _MAX_TERMS) -> list[str]:
    """High-information tokens of a memory's content — identifier-shaped or
    rare-English, per the entropy gate. Their whole-token presence in a
    response is evidence the memory was actually consumed."""
    try:
        return entropy_terms.high_entropy_terms(text or "")[:limit]
    except Exception:
        return []


def _read_json(path: pathlib.Path, default):
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError, ValueError):
        return default
    return data if isinstance(data, type(default)) else default


def _read_session(session_id: str) -> dict:
    data = _read_json(session_path(session_id), {})
    counts = data.get("counts") if isinstance(data.get("counts"), dict) else {}
    used = data.get("used") if isinstance(data.get("used"), list) else []
    noised = data.get("noised") if isinstance(data.get("noised"), list) else []
    return {"counts": counts, "used": used, "noised": noised}


def _write_session(session_id: str, data: dict) -> None:
    with contextlib.suppress(OSError, TypeError):
        session_path(session_id).write_text(json.dumps(data))


def record_turn_injections(session_id: str, memories: list[dict]) -> bool:
    """Record this turn's injected memories (id + terms); bump session counts.

    Returns True when a NEW turn was recorded, False on an identical
    re-record — Claude Code can fire UserPromptSubmit twice for one prompt
    (duplicate hook registration; measured live as every id at count 2 while
    the codex session recorded clean 1s), and the second fire must not double
    the session counts (callers also gate the inject ack on this).
    """
    if not session_id or not memories:
        return False
    turn: list[dict] = []
    for m in memories:
        mid = m.get("id")
        if not mid:
            continue
        turn.append({"id": mid, "terms": distinctive_terms(m.get("content", ""))})
    if not turn:
        return False
    if read_turn(session_id) == turn:
        return False  # the double fire — turn already recorded
    with contextlib.suppress(OSError, TypeError):
        turn_path(session_id).write_text(json.dumps(turn))
    sess = _read_session(session_id)
    for entry in turn:
        mid = entry["id"]
        sess["counts"][mid] = int(sess["counts"].get(mid, 0)) + 1
    _write_session(session_id, sess)
    return True


def read_turn(session_id: str) -> list[dict]:
    """This turn's injected ``[{"id", "terms"}]`` (``[]`` when none/unreadable)."""
    if not session_id:
        return []
    return _read_json(turn_path(session_id), [])


def reset_turn(session_id: str) -> None:
    """Consume the per-turn record (idempotent)."""
    if not session_id:
        return
    with contextlib.suppress(OSError):
        turn_path(session_id).unlink(missing_ok=True)


def detect_used(
    response: str, turn_memories: list[dict], *, min_overlap: int = 2
) -> list[str]:
    """Ids whose distinctive terms appear (whole-token) in ``response``.

    A memory with fewer than ``min_overlap`` terms needs ALL of them (and at
    least one); zero-term memories are never citation-detected (no signal —
    prose-only memories don't get spurious credit).
    """
    if not response:
        return []
    used: list[str] = []
    seen: set[str] = set()
    for m in turn_memories:
        mid = m.get("id")
        terms = [t for t in m.get("terms", []) if t]
        if not mid or mid in seen or not terms:
            continue
        needed = max(1, min(min_overlap, len(terms)))
        hits = sum(1 for t in terms if entropy_terms.contains_whole(response, t))
        if hits >= needed:
            seen.add(mid)
            used.append(mid)
    return used


def _scan_window_lines(
    transcript_path: str, cap_bytes: int, min_offset: int
) -> list[str]:
    """Decoded transcript lines in the scan window, oldest -> newest ([] on any
    trouble).

    Bounded to the tail ``cap_bytes`` of the file (2026-07-20, shares
    ``hooks.stop_tail_mb`` with ``tailor.hook.process_hook``): this used to
    ``read_text()`` the WHOLE transcript, the same shape that co-caused a live
    30GB daemon RSS balloon on the Stop path.

    ``min_offset`` (2026-07-25) scopes the window to entries written at/after an
    absolute file offset -- the transcript size when the turn started, per
    ``guardian.engagement_flag.turn_offset``. 0 means unscoped.
    """
    if not transcript_path:
        return []
    path = pathlib.Path(transcript_path)
    try:
        tail, tail_start = simba.hooks._tail.read_tail_bytes(path, cap_bytes)
    except OSError:
        return []
    if min_offset > tail_start:
        # Absolute -> window-relative. The offset normally lands exactly on a
        # line boundary (a size stamped between turns); when it lands mid-line
        # (the transcript was being written at stamp time) drop that partial
        # line rather than feeding a fragment to the JSON parser.
        cut = min_offset - tail_start
        on_boundary = tail[cut - 1 : cut] == b"\n"
        tail = tail[cut:]
        if not on_boundary:
            nl = tail.find(b"\n")
            tail = tail[nl + 1 :] if nl != -1 else b""
    return tail.decode("utf-8", errors="replace").strip().split("\n")


def _assistant_text(line: str) -> str:
    """The text parts of one assistant-message JSONL line ("" if it isn't one)."""
    if not line:
        return ""
    try:
        entry = json.loads(line)
    except (json.JSONDecodeError, ValueError):
        return ""
    message = entry.get("message", {})
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return ""
    content = message.get("content", [])
    if not isinstance(content, list):
        return ""
    parts = [
        item.get("text", "")
        for item in content
        if isinstance(item, dict) and item.get("type") == "text"
    ]
    return "\n".join(parts) if parts else ""


def extract_last_assistant_text(
    transcript_path: str,
    cap_bytes: int = _DEFAULT_TAIL_CAP_BYTES,
    min_offset: int = 0,
) -> str:
    """Last assistant message's text parts from a transcript JSONL ("" on any
    trouble). The leftover-turn fallback's response source when Stop never
    delivered one.

    The last assistant message is always near EOF, so a tail window is
    sufficient; one older than the window degrades to "" -- an empty
    leftover-turn fallback, an edge case already (Stop normally consumes the
    turn record before this ever runs).

    Single-message by design: use ``extract_turn_assistant_text`` when the
    caller needs everything the turn said, not just its final message.
    """
    for line in reversed(_scan_window_lines(transcript_path, cap_bytes, min_offset)):
        text = _assistant_text(line)
        if text:
            return text
    return ""


def extract_turn_assistant_text(
    transcript_path: str,
    cap_bytes: int = _DEFAULT_TAIL_CAP_BYTES,
    min_offset: int = 0,
) -> str:
    """EVERY assistant message's text in the turn window, oldest -> newest.

    A turn that calls tools splits its prose across several assistant messages:
    the opening text ships alongside the first tool_use, the closing text lands
    in a separate message after the last tool_result. Taking only the LAST
    message (2026-07-25) therefore saw a fraction of what the turn actually
    said -- measured live at 138 characters of tool preamble for a
    multi-thousand-character response. Both marker checks read this text, and
    the markers sit at opposite ends of a response (the 🦁☑ engagement echo
    opens it, ``[✓ rules]`` closes it), so a single-message read structurally
    could not see both: the echo-verify false-fired on every tool-using turn
    while the guardian check passed, and on a turn ending mid-tool-call both
    failed. Concatenating the window makes the check see the whole turn.

    Requires a real turn boundary: with ``min_offset`` <= 0 there is nothing
    separating this turn's messages from the previous turn's, and concatenating
    the whole tail would both blow up the text and let a STALE ``[✓ rules]``
    satisfy this turn's attestation -- so it degrades to
    ``extract_last_assistant_text``'s single-message behavior, exactly as
    before this function existed.
    """
    if min_offset <= 0:
        return extract_last_assistant_text(transcript_path, cap_bytes, min_offset)
    blocks = [
        text
        for text in (
            _assistant_text(line)
            for line in _scan_window_lines(transcript_path, cap_bytes, min_offset)
        )
        if text
    ]
    return "\n".join(blocks)


def backfill_response(hook_input: dict, cfg, min_offset: int = 0) -> str:
    """Backfill an absent/empty ``response`` from the transcript tail.

    Claude Code's Stop and SubagentStop payloads carry NO ``response`` field
    (only Codex and tests supply one) -- without this, every downstream
    consumer (guardian ``[✓ rules]`` signal check, engagement echo-verify,
    reasoning-verify, this module's own ``process_turn_outcome``) always saw
    ``""``, so the guardian check silently never ran and the engagement nudge
    fired on every turn regardless of what the agent actually said. This
    extracts what the turn's assistant messages said as a stand-in, using the
    same bounded-tail cap (``hooks.stop_tail_mb``) as
    ``extract_last_assistant_text``'s other caller. Accepts either
    ``transcript_path`` or ``transcriptPath`` in the payload (harness casing
    varies). Fail-soft: no transcript path, an unreadable transcript, or any
    other extraction trouble returns "" -- the behavior before this backfill
    existed. Callers should only invoke this when the payload's own
    ``response`` is absent/empty; a runtime-provided response always wins.

    ``min_offset`` scopes the scan to THIS turn's slice of the transcript. Given
    a real boundary this returns the WHOLE turn (see
    ``extract_turn_assistant_text`` for why a single message was not enough);
    0 means unscoped and degrades to the last message alone.
    """
    transcript_path = hook_input.get("transcript_path") or hook_input.get(
        "transcriptPath", ""
    )
    text = ""
    if transcript_path:
        try:
            cap_bytes = int(getattr(cfg, "stop_tail_mb", 16.0) * 1_000_000)
            text = extract_turn_assistant_text(
                transcript_path, cap_bytes=cap_bytes, min_offset=min_offset
            )
        except Exception:
            text = ""
    return _with_last_message(text, hook_input)


def _with_last_message(text: str, hook_input: dict) -> str:
    """Append the payload's ``last_assistant_message`` when *text* lacks it.

    Claude Code's Stop/SubagentStop payload carries the final message as
    ``last_assistant_message`` (verified with a headless run, 2026-11-28). The
    transcript read alone can miss it: the turn's closing message, which holds
    ``[✓ rules]``, may not be in the file yet when the hook runs, so the check
    saw only the turn's interim lines and false-fired. Appending keeps the
    whole-turn read (the markers sit at opposite ends of a response).
    """
    last = hook_input.get("last_assistant_message")
    if not isinstance(last, str) or not last.strip() or last.strip() in text:
        return text
    return f"{text}\n{last}" if text else last


def process_turn_outcome(session_id: str, response: str, cfg) -> None:
    """Convert a completed turn's injections into use/noise signals.

    Citation (distinctive-term whole-token overlap in ``response``) → POST
    feedback ``good``; repeat-injected-never-used → ONE weak ``bad`` per
    session. Consumes the per-turn record, so running it twice is a no-op.
    Shared by the Stop hook (the normal anchor) and the UserPromptSubmit
    leftover fallback (spec 33 round 2: measured live, a harness can simply
    never deliver Stop — the loop must not depend on it).
    """
    import simba.hooks._memory_client as memory_client

    turn = read_turn(session_id)
    used = detect_used(
        response,
        turn,
        min_overlap=getattr(cfg, "citation_min_term_overlap", 2),
    )
    for mid in used:
        memory_client.post_feedback(mid, "good", session=session_id)
    mark_used(session_id, used)
    reset_turn(session_id)
    for mid in sweep_noise(
        session_id, min_injects=getattr(cfg, "noise_min_injects", 2)
    ):
        memory_client.post_feedback(
            mid,
            "bad",
            weight=getattr(cfg, "noise_feedback_weight", 0.1),
            session=session_id,
        )


def mark_used(session_id: str, memory_ids: list[str]) -> None:
    """Record ids as used this session (exempts them from the noise sweep)."""
    if not session_id or not memory_ids:
        return
    sess = _read_session(session_id)
    sess["used"] = sorted(set(sess["used"]) | {m for m in memory_ids if m})
    _write_session(session_id, sess)


def sweep_noise(session_id: str, *, min_injects: int = 2) -> list[str]:
    """Ids injected ≥ ``min_injects`` times this session, never used, not yet
    noised. Marks them noised — each id is flagged at most once per session
    (the weak, asymmetric half of the feedback loop)."""
    if not session_id:
        return []
    sess = _read_session(session_id)
    used = set(sess["used"])
    noised = set(sess["noised"])
    out = sorted(
        mid
        for mid, n in sess["counts"].items()
        if int(n) >= min_injects and mid not in used and mid not in noised
    )
    if out:
        sess["noised"] = sorted(noised | set(out))
        _write_session(session_id, sess)
    return out
