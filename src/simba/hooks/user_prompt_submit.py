"""UserPromptSubmit hook — CORE extraction + memory recall.

Reads stdin JSON with user prompt, extracts CORE blocks from CLAUDE.md,
queries memory daemon for relevant memories, outputs combined context.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import contextvars
import itertools
import pathlib
import sys

import simba.guardian.extract_core
import simba.harness.client
import simba.hooks._memory_client
import simba.hooks.context_lanes
import simba.hooks.engagement
import simba.hooks.quoted_reply
import simba.hooks.recall_query
import simba.hooks.recall_triage
import simba.search.rag_context
from simba.harness.core import CanonicalResult


def _rlm_pointer_context(memories: list[dict], cwd_str: str | None) -> str:
    """Return an <rlm-pointers> block when rlm.inject_pointers is enabled.

    Reuses the memories already recalled this turn (no second recall) and
    surfaces navigable transcripts so the agent knows it can rlm_grep/rlm_peek
    them for lossless detail. Never raises into the hook.

    TODO(rlm): reusing the turn's recall (top-N at the hook's higher similarity
    bar) makes the nudge sparse — it only fires when a top hit is navigable. To
    surface pointers more reliably, do a dedicated wider route() here (top-5 at
    ~0.35) at the cost of one extra recall per prompt. Deferred.
    """
    import simba.config
    import simba.rlm.config  # registers the "rlm" section
    import simba.rlm.recall

    root = simba.rlm.recall.config_root(cwd_str)
    if not simba.config.load("rlm", root=root).inject_pointers:
        return ""
    pointers = simba.rlm.recall.pointers_from_memories(memories, cwd_str)
    nav = {}
    for pointer in pointers:
        if pointer.available and pointer.transcript_id:
            nav.setdefault(pointer.transcript_id, pointer)
    if not nav:
        return ""
    lines = [
        "<rlm-pointers>",
        "Lossless transcripts available — call rlm_grep/rlm_peek on these ids "
        "if the recalled snippets aren't enough:",
    ]
    lines += [
        f"  - {p.transcript_id} :: {p.snippet[:70]}"
        for p in itertools.islice(nav.values(), 3)
    ]
    lines.append("</rlm-pointers>")
    return "\n".join(lines)


def _cfg():
    """Load the hooks config section (registers it on first access)."""
    import simba.config
    import simba.hooks.config

    _ = simba.hooks.config  # ensure "hooks" section is registered
    return simba.config.load("hooks")


def _intent_prime(prompt: str, cwd_str: str | None, cfg, session_id: str) -> str:
    """Intent-primed doctrine injection (spec 28 Phase B). Default-OFF → "".

    When ``hooks.intent_priming_enabled`` is on, classify the prompt against the
    project's doctrine triggers (cheap embedding match via the daemon's loaded
    embedder — no LLM on the hot path) and return an ``<intent-priming>`` block
    naming the matched doctrine + applicable gates. A matched risk-tier doctrine
    additionally arms the preflight mandate for the turn (so the PreToolUse gate
    fires) and appends the mandate instruction. Fail-open: any error returns ""
    (priming is advisory). OFF → byte-identical to today (no doctrine load).
    """
    if not getattr(cfg, "intent_priming_enabled", False):
        return ""
    if not prompt or not cwd_str:
        return ""
    try:
        import simba.doctrine.priming
        import simba.doctrine.store
        import simba.hooks._memory_client

        doctrines = simba.doctrine.store.list_doctrines(
            project_path=cwd_str, cwd=pathlib.Path(cwd_str)
        )
        if not doctrines:
            return ""
        result = simba.doctrine.priming.prime(
            prompt,
            doctrines=doctrines,
            embed_fn=simba.hooks._memory_client.embed_text,
            min_similarity=getattr(cfg, "intent_priming_min_similarity", 0.55),
            max_doctrines=getattr(cfg, "intent_priming_max_doctrines", 3),
        )
    except Exception:
        return ""
    if not result.text:
        return ""

    parts = [result.text]
    # MANDATE: when a risk-tier doctrine was primed and the mandate is on, arm the
    # gate for this turn and tell the agent its first action is `simba preflight`.
    if result.risk_primed and getattr(cfg, "preflight_mandate_enabled", False):
        with contextlib.suppress(Exception):
            import simba.guardian.preflight_flag

            simba.guardian.preflight_flag.arm_mandate(session_id)
        sid = f" --session {session_id}" if session_id else ""
        parts.append(
            "<preflight-mandate>\n"
            f"Your first action this turn is `simba preflight{sid} "
            '"<your task>"` — it surfaces the doctrine + applicable rules and is '
            "required before any mutating tool (the gate blocks otherwise).\n"
            "</preflight-mandate>"
        )
    return "\n\n".join(parts)


def _task_snapshot_context(cwd_str: str | None, cfg, session_id: str) -> str:
    """Return the compact active task snapshot for this project/session."""
    if not getattr(cfg, "task_snapshot_injection_enabled", True):
        return ""
    if not cwd_str:
        return ""
    try:
        import simba.db
        import simba.task_snapshot as snapshots

        cwd = pathlib.Path(cwd_str)
        project_path = str(cwd.resolve())
        with simba.db.connect(cwd):
            row = snapshots.latest(project_path=project_path, session_id=session_id)
            if row is None and session_id:
                row = snapshots.latest(project_path=project_path)
            return snapshots.render(row) if row is not None else ""
    except Exception:
        return ""


def _reset_turn_flags(session_id: str) -> None:
    """Clear the per-turn preflight + mandate flags at the turn boundary (spec 28).

    UserPromptSubmit is the start of a turn, so any preflight/arm flag from the
    previous turn is stale. Fail-soft (best-effort tempfile unlinks).
    """
    if not session_id:
        return
    with contextlib.suppress(Exception):
        import simba.guardian.preflight_flag

        simba.guardian.preflight_flag.reset_preflight(session_id)
        simba.guardian.preflight_flag.reset_mandate(session_id)


def _turn_transcript_offset(transcript_path: str) -> int:
    """Transcript size right now — where THIS turn's entries will start.

    Stamped into the engagement record so Stop can scope its response backfill
    to the current turn (see ``guardian.engagement_flag.turn_offset``). Nothing
    of this turn has been written yet at UserPromptSubmit time, so the current
    size is an exact lower bound. Fail-soft: no path / unreadable → 0
    (unscoped, i.e. the pre-2026-07-25 behavior).
    """
    if not transcript_path:
        return 0
    try:
        return pathlib.Path(transcript_path).stat().st_size
    except OSError:
        return 0


def _engagement_marker(
    cfg, memories: list[dict], session_id: str, transcript_path: str = ""
) -> str:
    """Tier-1 engagement ledger (spec 27): the simba-EMITTED ``🦁☑`` line.

    Built deterministically from THIS turn's recall (count + top similarity), so
    even a zero-recall turn emits ``🦁☑ idle``. Records the ledger — and the
    turn's transcript cursor — for the Stop echo-verify. Default-OFF → ""
    (byte-identical to today). Fail-soft.
    """
    if not getattr(cfg, "engagement_marker_enabled", False):
        return ""
    try:
        import simba.hooks.engagement

        top = float(memories[0].get("similarity", 0.0)) if memories else 0.0
        ledger = simba.hooks.engagement.prompt_ledger(
            memory_count=len(memories), top_similarity=top
        )
    except Exception:
        return ""
    with contextlib.suppress(Exception):
        import simba.guardian.engagement_flag

        simba.guardian.engagement_flag.reset_engagement(session_id)
        simba.guardian.engagement_flag.record_engagement(
            session_id,
            ledger=ledger,
            transcript_offset=_turn_transcript_offset(transcript_path),
        )
    # The echo contract rides with the marker (config-gated, so off ⇒ byte-
    # identical). The bare ``ledger`` line is what Stop verifies the echo of.
    return (
        "<engagement-marker>\n"
        f"{ledger}\n"
        "Echo the 🦁☑ line above verbatim in your response so this simba "
        "interaction is auditable.\n"
        "</engagement-marker>"
    )


def _user_lane_context(prompt: str, main_memories: list[dict]) -> str:
    """ONE cross-project PREFERENCE slot (spec 33 Phase 3) — the portable user
    model. High floor, one result, deduped against the main recall, rendered
    as ``source="user-model"``. Default-off via ``memory.user_lane_enabled``;
    fail-soft ""."""
    try:
        mcfg = simba.hooks._memory_client._memory_cfg()
        if not getattr(mcfg, "user_lane_enabled", False):
            return ""
        lane = simba.hooks._memory_client.recall_memories(
            prompt,
            project_path=None,
            min_similarity=float(getattr(mcfg, "user_lane_min_similarity", 0.55)),
            max_results=int(getattr(mcfg, "user_lane_max_results", 1)),
            filters={"types": ["PREFERENCE"]},
        )
        seen = {m.get("id") for m in main_memories if m.get("id")}
        lane = [m for m in lane if m.get("id") not in seen]
        if not lane:
            return ""
        return simba.hooks._memory_client.format_memories(lane, source="user-model")
    except Exception:
        return ""


def _should_inject_core(cfg, session_id: str) -> bool:
    """Decide whether to (re)inject the CORE block this prompt (spec 25).

    When the ``guardian_signal_gated`` lever is OFF (default), always inject —
    byte-identical to today's behavior. When ON, defer to the per-session signal
    flag (fail-open: any error → inject, never silently drop the rules).
    """
    if not getattr(cfg, "guardian_signal_gated", False):
        return True
    try:
        import simba.guardian.signal_flag

        return simba.guardian.signal_flag.should_inject(session_id)
    except Exception:
        return True


def _recall_prompt(prompt: str, project_path: str | None, cfg) -> list[dict]:
    def recall(query: str) -> list[dict]:
        return simba.hooks._memory_client.recall_memories(
            query, project_path=project_path, min_similarity=cfg.prompt_min_similarity
        )

    client = (
        simba.harness.client.get_origin_client() or simba.harness.client.detect_client()
    )
    if client != simba.harness.client.PI:
        return recall(prompt)

    limit = cfg.default_max_results
    queries = simba.hooks.quoted_reply.recall_queries(
        prompt, min_length=cfg.prompt_min_length, limit=limit
    )
    if len(queries) == 1:
        return recall(queries[0])

    # Pi has one hook deadline. Query in parallel and preserve daemon attribution
    # by propagating the caller's request context into each worker.
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(queries)) as executor:
        futures = [
            executor.submit(contextvars.copy_context().run, recall, query)
            for query in queries
        ]
        batches = [future.result() for future in futures]

    # Interleave by rank so each question contributes before any fills the
    # budget. A memory relevant to two questions still takes only one slot.
    selected = {}
    for rank in itertools.zip_longest(*batches):
        for memory in rank:
            if memory is not None:
                key = memory.get("id") or (memory.get("type"), memory.get("content"))
                selected.setdefault(key, memory)
                if len(selected) >= limit:
                    return list(selected.values())
    return list(selected.values())


def run(hook_input: dict) -> CanonicalResult:
    """Run the UserPromptSubmit hook pipeline. Returns a CanonicalResult."""
    prompt = hook_input.get("prompt", "")
    cwd_str = hook_input.get("cwd")
    session_id = hook_input.get("session_id", "")
    # Path derives from payload only \u2014 dispatch may run in the daemon process
    # whose own cwd differs from the agent's.
    cwd = pathlib.Path(cwd_str) if cwd_str else None

    cfg = _cfg()
    lanes: list[simba.hooks.context_lanes.ContextLane] = []

    # 0. Turn boundary (spec 28): clear last turn's per-turn preflight/mandate flags
    #    so this turn starts un-armed. No-op (and no output change) unless either
    #    intent-priming or the mandate is enabled.
    if getattr(cfg, "intent_priming_enabled", False) or getattr(
        cfg, "preflight_mandate_enabled", False
    ):
        _reset_turn_flags(session_id)

    # 1. Guardian: extract CORE blocks from CLAUDE.md.
    #    Only when the payload carried a cwd — extract_core.main(cwd=None) falls
    #    back to Path.cwd(), which inside the daemon is the wrong project.
    #    When guardian_signal_gated is ON (spec 25), skip the block while the
    #    rules are still present (prior response carried [✓ rules]); re-inject
    #    when they've decayed / on the first prompt. Fail-open: error → inject.
    core_blocks = ""
    if cwd is not None and _should_inject_core(cfg, session_id):
        core_blocks = simba.guardian.extract_core.main(cwd=cwd)
    if core_blocks:
        lanes.append(
            simba.hooks.context_lanes.ContextLane(
                "guardian",
                core_blocks,
                getattr(cfg, "context_lane_guardian_chars", 12000),
                protected=True,
            )
        )

    task_ctx = _task_snapshot_context(cwd_str, cfg, session_id)
    if task_ctx:
        lanes.append(
            simba.hooks.context_lanes.ContextLane(
                "task",
                task_ctx,
                getattr(cfg, "context_lane_task_chars", 800),
            )
        )

    triage = None
    retrieval_allowed = True
    if (
        prompt
        and len(prompt) >= cfg.prompt_min_length
        and getattr(cfg, "recall_triage_enabled", False)
    ):
        triage = simba.hooks.recall_triage.classify(prompt)
        retrieval_allowed = triage.should_retrieve
        if getattr(cfg, "recall_triage_emit_diagnostics", False):
            lanes.append(
                simba.hooks.context_lanes.ContextLane(
                    "diagnostics",
                    simba.hooks.recall_triage.render(triage),
                    getattr(cfg, "context_lane_diagnostics_chars", 800),
                )
            )

    # 2. Memory: recall relevant memories using prompt
    memories: list[dict] = []
    query = simba.hooks.recall_query.recall_query(prompt, cfg)
    if retrieval_allowed and query and len(query) >= cfg.prompt_min_length:
        project_path = str(cwd) if cwd_str else None
        memories = _recall_prompt(query, project_path, cfg)
        formatted = simba.hooks._memory_client.format_memories(
            memories, source="user-prompt", query=query
        )
        # Cross-project user lane (spec 33 Phase 3): rides in the recall lane
        # so it shares the recall budget. Default-off → "" (byte-identical).
        user_lane = _user_lane_context(prompt, memories)
        recall_text = "\n\n".join(t for t in (formatted, user_lane) if t)
        if recall_text:
            lanes.append(
                simba.hooks.context_lanes.ContextLane(
                    "recall",
                    recall_text,
                    getattr(cfg, "context_lane_recall_chars", 4000),
                )
            )

    # 2c. Usage signals (spec 33 Phase 1): record this turn's injected ids +
    #     distinctive terms for the Stop citation check, and ack the inject to
    #     the daemon ledger (match/inject split). v1 treats the recalled set as
    #     injected — lanes trim only when context_lanes_enabled. Both levers
    #     default-off; fail-soft. new_turn dedupes the duplicate-registration
    #     double fire (measured live: every id at count 2 per Claude prompt) —
    #     the second identical record returns False and the ack is skipped
    #     with it. With signals off there is no turn record to compare, so
    #     ack-only setups still ack per fire.
    new_turn = True
    if getattr(cfg, "usage_signals_enabled", False) and session_id:
        with contextlib.suppress(Exception):
            # `as` form: a bare `import simba.hooks.usage_signals` would bind
            # the local name `simba` and shadow the module-level import for
            # the rest of this function.
            import simba.hooks.usage_signals as usage_signals

            # Leftover-turn fallback (spec 33 round 2): a still-present turn
            # record means Stop never consumed it — measured live in this very
            # harness (un-swept counts, the capsule never signal-gated).
            # Process it now from the transcript's last assistant message;
            # UserPromptSubmit is the one hook that provably fires every turn.
            # When Stop DID run, the record is gone and this is a no-op.
            if usage_signals.read_turn(session_id):
                # Bounded tail (2026-07-20): reuse hooks.stop_tail_mb, the same
                # cap tailor.hook and the Stop-side reader key off of.
                tail_cap_bytes = int(getattr(cfg, "stop_tail_mb", 16.0) * 1_000_000)
                prev_response = usage_signals.extract_last_assistant_text(
                    hook_input.get("transcript_path", ""), cap_bytes=tail_cap_bytes
                )
                if prev_response:
                    usage_signals.process_turn_outcome(session_id, prev_response, cfg)
            if memories:
                new_turn = usage_signals.record_turn_injections(session_id, memories)
    if memories and new_turn and getattr(cfg, "recall_ack_enabled", False):
        with contextlib.suppress(Exception):
            simba.hooks._memory_client.ack_injected([m.get("id", "") for m in memories])

    # 2b. Intent priming (spec 28): prime matched doctrine + applicable gates from
    #     the stated intent. Default-OFF → "" (byte-identical to today).
    prime_ctx = _intent_prime(prompt, cwd_str, cfg, session_id)
    if prime_ctx:
        lanes.append(
            simba.hooks.context_lanes.ContextLane(
                "doctrine",
                prime_ctx,
                getattr(cfg, "context_lane_doctrine_chars", 2000),
            )
        )

    # 3. Search: project memory + QMD context
    if (
        retrieval_allowed
        and cwd is not None
        and prompt
        and len(prompt) >= cfg.prompt_min_length
    ):
        try:
            search_ctx = simba.search.rag_context.build_context(prompt, cwd)
            if search_ctx:
                lanes.append(
                    simba.hooks.context_lanes.ContextLane(
                        "rag",
                        search_ctx,
                        getattr(cfg, "context_lane_rag_chars", 2500),
                    )
                )
        except Exception:
            pass

    # 4. RLM: surface navigable transcript pointers (opt-in via rlm.inject_pointers)
    if memories:
        with contextlib.suppress(Exception):
            rlm_ctx = _rlm_pointer_context(memories, cwd_str)
            if rlm_ctx:
                lanes.append(
                    simba.hooks.context_lanes.ContextLane(
                        "rlm",
                        rlm_ctx,
                        getattr(cfg, "context_lane_rlm_chars", 1500),
                    )
                )

    if cwd is not None and retrieval_allowed:
        with contextlib.suppress(Exception):
            from simba.sessions import evidence

            if evidence.enabled(cwd):
                lanes.append(
                    simba.hooks.context_lanes.ContextLane(
                        "session-evidence", evidence.GUIDANCE, 400
                    )
                )

    # 5. Engagement marker (spec 27): the simba-EMITTED 🦁☑ ledger of what this
    #    turn surfaced. Leads the injected context so it is the glanceable first
    #    line. Default-OFF → "" (byte-identical to today).
    marker = _engagement_marker(
        cfg, memories, session_id, hook_input.get("transcript_path", "")
    )
    if marker:
        lanes.insert(
            0,
            simba.hooks.context_lanes.ContextLane(
                "diagnostics",
                marker,
                getattr(cfg, "context_lane_diagnostics_chars", 800),
                protected=True,
            ),
        )

    rendered = simba.hooks.context_lanes.render(
        lanes, enabled=getattr(cfg, "context_lanes_enabled", False)
    )
    combined = rendered.text
    if combined:
        tokens = len(combined) // 4
        tags = f"~{tokens} tokens"
        if core_blocks:
            tags += " | \u2713 rules"
        line = simba.hooks.engagement.footer(tags)
        combined += f"\n{line}"
        print(line, file=sys.stderr)
    return CanonicalResult(additional_context=combined, memory_count=len(memories))


def main(hook_input: dict) -> str:
    """Run the UserPromptSubmit hook and render the Claude/Codex envelope."""
    import simba.harness.adapters.claude as claude

    return claude.render("UserPromptSubmit", run(hook_input))
