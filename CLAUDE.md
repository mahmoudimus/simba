# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

<!-- BEGIN SIMBA:core_ref -->
**Read `.claude/rules/CORE_INSTRUCTIONS.md` for rules that apply to ALL contexts (main session + subagents).**

When dispatching subagents, inject the contents of that file into the prompt.
<!-- END SIMBA:core_ref -->

## Repository Overview

This is a single pure-Python package — `simba-ai`, distributed on PyPI, source under `src/simba/`.
It extends coding agents (Claude Code, Codex, pi) with persistent memory, error capture, rule
reinforcement, and search, all injected through those agents' hook systems.

It began as a monorepo of four JS/Bash tools (`claude-tailor`, `claude-memory`,
`claude-turbo-search`, `claude-md-memory-guardian`). All four were consolidated into Python and
their directories removed — the names survive only as subpackage names (`simba.tailor`,
`simba.memory`, `simba.search`, `simba.guardian`). There is no Node.js in this repo.

## Architecture

Hooks inject behavior at agent lifecycle points. Handler modules live in `src/simba/hooks/`;
registration is plugin-level via `.claude-plugin/hooks.json`, dispatched as `simba hook <Event>`.

```
SessionStart       → daemon health/auto-start, tailor context line, memory count, lifecycle inbox
UserPromptSubmit   → memory recall, guardian CORE re-injection, engagement marker
PreToolUse         → context injection from vector DB, redirects, doctrine preflight
PostToolUse        → usage signals, activity tracking
PostToolBatch      → batched post-tool lane (default-OFF; see docs/plans)
PreCompact         → export transcripts for learning extraction, compact relay
Stop               → guardian [✓ rules] signal check + tailor error capture + reasoning verify
SubagentStop       → doctrine verify (Tier 2) only
```

Hook I/O: read JSON from stdin, write `{ hookSpecificOutput: { hookEventName, additionalContext } }`
to stdout. Silent failure — hooks exit 0 when conditions aren't met.

**Three runtimes, one Python core:**

| Runtime | Registration | Events |
|---------|--------------|--------|
| Claude Code | `.claude-plugin/hooks.json` | the 8 above |
| Codex | `.codex/hooks.json` | same, minus PostToolBatch, plus PermissionRequest |
| pi | `~/.pi/agent/extensions/simba.ts` | bridges lifecycle events to the daemon's `POST /hook/{event}` (CLI fallback) |

Install per runtime: `simba install` / `simba codex-install` / `simba pi-install`.

## Subsystems (`src/simba/`)

| Package | Role |
|---------|------|
| `memory/` | Semantic memory daemon (port 8741) — LanceDB vectors + SQLite FTS5 mirror, hybrid RRF recall, decay/hygiene/promotions |
| `tailor/` | Stop-hook error capture → `reflections` table |
| `guardian/` | CORE rule extraction from `.claude/rules/CORE_INSTRUCTIONS.md` + `[✓ rules]` signal check |
| `search/` | Per-project session memory and semantic search integration |
| `kg/` | Knowledge graph: facts, BM25/FTS retrieval, injection |
| `rlm/` | Recursive Language Model layer — lossless transcript navigation |
| `episodes/` | Episodic consolidation (L2): roll a session's memories into one EPISODE |
| `reflection/` | Cross-session insight synthesis (L4) |
| `doctrine/` | Intent-primed doctrine + mandated preflight |
| `redirect/` | Steer bare tool calls to more efficient tooling |
| `workflow/` | Embedded pure-Python durable-workflow engine (queue + lease) |
| `orchestration/` | Async agent dispatch, status tracking, process management |
| `eval/` | Recall-quality benchmarks (LoCoMo, LongMemEval, HaluMem) |
| `neuron/` | Neuro-symbolic logic server (Datalog/Z3 MCP) |
| `transcripts/`, `sessions/` | Transcript resolution, indexing, distillation |
| `llm/` | Synchronous in-process LLM client (rerank, extraction) |
| `codex/`, `pi/`, `harness/` | Per-runtime adapters and shared harness plumbing |

### memory daemon

- HTTP API: `POST /store`, `POST /recall`, `GET /health`, `GET /stats`, `GET /list`,
  `DELETE /memory/{id}`, `POST /hook/{event}`, `POST /maintenance/run`, `POST /compact`,
  `GET /digest`, `POST /memory/{id}/feedback`, `POST /restart`
- Embeddings in-process via llama-cpp-python (GGUF, auto-downloaded); no external embedding service
- Embedding model: Nemotron-3-Embed-1B Q8_0 GGUF (2048-d); task prefixes `passage: ` on store, `query: ` on recall
- Similarity: 0.35 min for recall, 0.92 for duplicate detection
- Memory types: GOTCHA, WORKING_SOLUTION, PATTERN, DECISION, FAILURE, PREFERENCE

### tailor

- `hook.py` — reads the transcript tail, detects errors via regex, normalizes them for clustering
  (line numbers → `:LINE:COL`, paths → `/PATH/`), writes rows to the `reflections` table in
  `.simba/simba.db`. Invoked from `hooks/stop.py` and `simba codex-finalize`.
  `.simba/tailor/reflections.jsonl` is the legacy store, read only by `simba db migrate`.
  `normalize_snippet()` / `detect_error()` are also reused by `transcripts/distill.py`.
- `session_start.py` — the `Time: … | Git: …` context line emitted at SessionStart.
- `status.py` — error-frequency/co-occurrence helpers. Currently has no production caller
  (tests only).
- Read path: `memory/maintenance.py::_cluster_repeat_failures` groups reflections by signature and
  surfaces REPEAT FAILURE clusters (read-only, every heartbeat). Inspect with
  `simba db reflections [--limit N] [--type T]`.

### guardian

- Extracts `SIMBA:core` marker blocks from `.claude/rules/CORE_INSTRUCTIONS.md` and re-injects them
  on every prompt. Scan is deliberately limited to top-level `CLAUDE.md`, `AGENTS.md`, and
  `.claude/rules/{core_filename}` — broader scanning caused verbosity blowups.
- Checks responses for the `[✓ rules]` signal; missing → re-inject.
- `simba markers audit` checks marker health.

## Build & Test Commands

```bash
uv sync                           # Create venv and install deps
uv run pytest                     # Run all tests
uv run pytest -x                  # Stop on first failure
uv run pytest -k "test_name"      # Run specific test
uv run ruff check src/ tests/     # Lint
uv run ruff format src/ tests/    # Format (black-compatible)
uv run ruff check --fix src/      # Auto-fix lint issues
```

Python >= 3.13, uv for dependency management, setuptools build backend, PEP 621 src layout.

## Key Patterns

**All config via `simba config`**: every configurable value is a field on a `@configurable`
dataclass, gettable/settable via `simba config get/set <section>.<key>`. No hidden constants, no
env-var-only config. Note the daemon freezes config at startup — most changes need a restart.

**Append-only storage**: LanceDB for vectors, JSONL for transcripts, SQLite tables for reflections
and derived indexes. Never overwrite memory files.

**Error normalization** (tailor): errors are normalized before clustering — line numbers, hex
addresses, large numbers, and paths are replaced with tokens so similar errors group together.

**Daemon lifecycle**: the SessionStart hook checks daemon health, auto-starts if down, and polls up
to 15 times at 300ms intervals before giving up.

**Bounded reads**: hooks must never slurp whole transcripts — multi-GB rollout files exist. Use
`hooks/_tail.py` bounded readers; unbounded `read_text()`/`read_bytes()` on transcripts is a
regression (see the RSS watchdog incidents in `docs/plans/`).

**SoTA levers graduate to default-ON**: a daemon lever measured (real, attributed, re-runnable A/B)
to reach SoTA-or-at-par flips its default to `True` in the same change. Default-OFF stays the rule
for unmeasured, situational, or negative levers.
