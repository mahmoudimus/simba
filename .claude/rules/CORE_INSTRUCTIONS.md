# Core Instructions

These instructions apply to ALL contexts (main session + subagents).
Managed by SIMBA markers — run `simba markers audit` to check health.

This file lives in `.claude/rules/` so Claude Code auto-loads it every session.
Critical rules are wrapped in `SIMBA:core` markers so the guardian hook
re-injects them after context compaction.

---

<!-- BEGIN SIMBA:core -->
## Critical Constraints

- **Pure Python**: All code lives under `src/simba/`. No Node.js, no external services.
- **Append-only storage**: Never overwrite memory files — LanceDB for vectors, JSONL for transcripts, SQLite for reflections
- **Hook I/O protocol**: Read JSON from stdin, write `{ hookSpecificOutput: { hookEventName, additionalContext } }` to stdout
- **Hooks are plugin-level**: Registered via `.claude-plugin/hooks.json`, invoked as `simba hook <Event>`
- **No external embedding services**: llama-cpp-python loads Nemotron-3-Embed-1B Q8_0 GGUF in-process. Task prefixes: "passage: " (store), "query: " (recall)
- **Memory content cap = `memory.max_content_length` (default 200)**: Enforced on storage; use the context field for details. Single source of truth — `simba.memory.config.resolve_max_content_length()` drives both enforcement and the "keep content under N chars" guidance in every extraction/digest/episode/reflection prompt. Never hardcode the number.
- **All config via `simba config`**: Every configurable value must be a field on a `@configurable` dataclass, gettable/settable via `simba config get/set <section>.<key>`. No hidden constants or env-var-only config.
- **SoTA levers graduate to default-ON**: a DAEMON lever MEASURED (real, attributed, re-runnable A/B) to reach SoTA-or-at-par flips its default to True in the same change (cite the measurement in the config comment; fix default-assertion tests). Default-OFF stays the rule for UNMEASURED / situational / negative levers. Eval/answerer levers (reader/judge) live in bench config, not the daemon.
- **CORE rules graduate OUT when they become a gate**: guardian = *presence* (a rule re-injected into context; broad, probabilistic; fights context decay — necessary). gate = *enforcement* (redirect / TOOL_RULE / pitfall; narrow, deterministic — sufficient). When a CORE rule becomes a deterministic gate, it graduates OUT of this `SIMBA:core` block to reclaim the per-turn re-injection tokens — the gate now guarantees the behavior, so the probabilistic presence layer is redundant (cite the gate in the removal commit). Inverse of the SoTA rule: there a measured win flips a lever ON; here a deterministic enforcement removes a reminder.

**Signal**: End every response with `[✓ rules]` to confirm you have full project context. If you cannot remember these rules, say so immediately.
<!-- END SIMBA:core -->

---

<!-- BEGIN SIMBA:build_commands -->
## Build & Test Commands

```bash
uv sync                           # Install deps
uv run pytest                     # Run all tests
uv run pytest -x                  # Stop on first failure
uv run pytest -k "test_name"      # Run specific test
uv run ruff check src/ tests/     # Lint
uv run ruff format src/ tests/    # Format
uv run ruff check --fix src/      # Auto-fix lint
```
<!-- END SIMBA:build_commands -->

---

<!-- BEGIN SIMBA:environment -->
## Environment

- Source layout: `src/simba/` (PEP 621, setuptools build backend)
- Python >= 3.13, uv for dependency management, ruff for lint/format
- Memory daemon port: 8741 (configurable via `simba config set memory.port`)
- Embedding model: Nemotron-3-Embed-1B Q8_0 (2048-d, ~1.1 GB GGUF, auto-downloaded from Hugging Face)
- DB path: `.simba/memory/memories.lance` (LanceDB)
- Keyword mirror: `.simba/memory/memory_fts.db` (SQLite FTS5 bm25/trigram, derived)
- Similarity: 0.35 min for recall, 0.92 for duplicate detection
- Recall is hybrid: vector + BM25 fused via RRF (`memory.hybrid_enabled`, on by default)
<!-- END SIMBA:environment -->

---

<!-- BEGIN SIMBA:workflow -->
## Workflow

- 8 Claude Code hooks: SessionStart, UserPromptSubmit, PreToolUse, PostToolUse, PostToolBatch, PreCompact, Stop, SubagentStop
- Codex hooks (`.codex/hooks.json`): same set minus PostToolBatch, plus PermissionRequest
- pi extension (`~/.pi/agent/extensions/simba.ts`): subscribes to session_start, before_agent_start, agent_end, session_before_compact; bridges to `simba` via daemon HTTP (CLI fallback). Installed by `simba pi-install`.
- Daemon auto-starts on SessionStart (polls 15x at 300ms intervals)
- PreCompact exports transcripts to ~/.claude/transcripts/{sessionId}/
- Guardian extracts SIMBA:core blocks and re-injects on every prompt
- Silent failure: hooks exit 0 gracefully when conditions aren't met
<!-- END SIMBA:workflow -->
