# Simba

> *"Remember who you are."* — Mufasa

[![CI](https://github.com/mahmoudimus/simba/actions/workflows/ci.yml/badge.svg)](https://github.com/mahmoudimus/simba/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Runtimes: Claude Code + Codex + pi](https://img.shields.io/badge/runtimes-Claude%20Code%20%2B%20Codex%20%2B%20pi-8a2be2.svg)](#codex-support)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A unified memory + reasoning plugin for **Claude Code**, **Codex**, and **[pi](https://github.com/earendil-works/pi)** — the local-first coding agent. It combines semantic memory, CLAUDE.md rule enforcement, neuro-symbolic logic (Z3 + Datalog), project-aware search, and **RLM lossless transcript recall** into a single pure-Python package — with full hook integration and native skills across all three runtimes.

## Quick Start

```bash
# Install (editable — picks up source changes immediately)
uv tool install -e /path/to/simba

# Register hooks in Claude Code
simba install

# Done. Start a Claude Code session and everything auto-starts.
```

## Installation

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) for dependency management

### Install from source (editable)

Recommended during development. Source changes take effect immediately.

```bash
git clone git@github.com:mahmoudimus/simba.git
cd simba
uv tool install -e .
```

The `simba` binary is installed to `~/.local/bin/simba` (ensure this is on your PATH).

### Install from git

```bash
# latest main
uv tool install git+https://github.com/mahmoudimus/simba.git
# a specific release
uv tool install git+https://github.com/mahmoudimus/simba.git@v0.2.0
```

### Install from PyPI

Published as **`simba-ai`** (the name `simba` was taken); the import package and
the CLI are still `simba`:

```bash
uv tool install simba-ai          # or: pip install simba-ai
simba install --global
```

The **core** install (KG, sync, config CLI, hooks, neuro-symbolic logic) has no
heavy ML dependencies. The in-process semantic-memory daemon needs the optional
`embed` extra (LanceDB + llama-cpp-python + huggingface-hub):

```bash
uv tool install 'simba-ai[embed]'   # or: pip install 'simba-ai[embed]'
```

Without `[embed]`, `simba memory start` exits with a clear ImportError telling
you to install the extra; everything else works.

### Upgrading

An **editable** install (`uv tool install -e .`) picks up source changes whenever
its checkout is updated — no reinstall. A **non-editable** install is a frozen
copy: upgrade it explicitly, and re-run `simba install` so the new hooks + skills
are written into `~/.claude/` (the installer now *updates* existing skills):

```bash
uv tool upgrade simba          # or: uv tool install --reinstall git+...@v0.2.0
simba install --global         # refresh hooks + bundled skills
```

See [CHANGELOG.md](CHANGELOG.md) for what's in each release. Releases are cut from
`v*` tags (`.github/workflows/release.yml`): the tag builds the wheel + sdist and
publishes a GitHub Release with the matching CHANGELOG section.

### Register hooks

```bash
simba install             # Register hooks + skills in current project (Claude Code)
simba install --global    # Register hooks + skills globally (~/.claude/)
simba install --remove    # Remove hooks and skills
simba codex-install       # Set up Codex hooks + skills (see Codex Support)
simba pi-install          # Install the pi bridge extension (see pi Support)
```

`simba install` also registers the `simba-rlm` transcript-navigation MCP server with Claude Code (user scope), and `simba codex-install` registers it with Codex. `--remove` unregisters it only when the entry is simba's own.

## Codex Support

Simba ships both Codex-native skills and a full Codex hook integration.

### Hooks

`.codex/hooks.json` registers the same handlers Claude Code uses, so memory
recall, rule reinforcement, and TOOL_RULE checks all fire under Codex too.
Codex's event set differs slightly: it supports `PreCompact` and also exposes a
`PermissionRequest` event that Claude Code doesn't expose.

| Event | Claude Code | Codex |
|-------|-------------|-------|
| SessionStart | ✓ | ✓ |
| UserPromptSubmit | ✓ | ✓ |
| PreToolUse | ✓ | ✓ |
| PostToolUse | ✓ | ✓ |
| Stop | ✓ | ✓ |
| PreCompact | ✓ | ✓ |
| PermissionRequest | — | ✓ |

Run `simba codex-install` to set up everything Codex needs:

```bash
simba codex-install           # Install user-level hooks, skills, and the RLM MCP server
simba codex-install --remove  # Remove Simba's user-level Codex integration
```

The installer merges Simba's definitions into `$CODEX_HOME/hooks.json` (usually
`~/.codex/hooks.json`). The commands use an absolute entry point so local
desktop chats and CLI sessions can load them from any checkout, including
linked worktrees. Review the definitions in **Settings > Hooks** or CLI
`/hooks` and trust them once. Codex asks you to review them again if they change.

Codex combines user and project hook sources. If a project already declares
Simba hooks, disable the duplicate project definitions or remove those entries
from the project file. Review individual entries to keep its other hooks active.
Uninstalling Simba keeps other definitions and the shared Codex hooks setting.

### Linked worktrees

Linked worktrees use the primary checkout's Simba config, project database,
and QMD collection. Semantic memory maps to the equivalent path in the
primary checkout, including package scopes. QMD snippets from the primary
checkout are labeled so you can check branch-specific details in the active
worktree. Sessions keep their own worktree and transcript paths.

For a single daemon across repositories, set `memory.db_path` globally to the
absolute directory of the existing memory store shown by `simba codex-status`.
This also selects the same store if a hook starts the daemon from another
repository while the normal daemon service is down.

After updating the memory daemon, preview old semantic-memory scopes for one
repository with `simba memory normalize-scopes --repo /path/to/repo`. The preview
shows each source and destination with a row count. `--run` requires `--repo`
and applies that repository's plan to the vector and keyword stores. This
command does not merge legacy worktree-local SQLite databases.

### Skills + CLI

```bash
simba codex-install           # Install user-level Codex integration
simba codex-install --remove  # Remove Simba's user-level Codex integration
simba codex-status            # Check daemon health + extraction status
simba codex-status --auto-extract
                              # Explicit raw-JSONL fallback extraction
simba codex-extract           # Print manual extraction prompt for latest transcript
simba codex-extract --run     # Run the conservative heuristic extractor now
simba codex-extract --run --trace
                              # Also write a JSONL analysis trace artifact
simba codex-curate --latest   # Write a review report for the newest trace
simba codex-curate --trace .simba/analysis_runs/<run>.jsonl --json
                              # Write a stable JSON curator report
simba codex-curate review .simba/curator_runs/<run>.json --accept 0
                              # Append review labels and print store commands
simba codex-recall "<query>"  # Query semantic memory via /recall
simba codex-finalize          # Run end-of-task signal/error checks
simba codex-automation        # Print a suggested Codex automation directive
simba sessions index --latest # Index newest raw transcript messages
simba sessions search "error text"
                              # Search raw message sidecar without hook context
simba task snapshot save --task "..." --next-step "..."
                              # Save compact current-work state
```

`simba codex-status` renders the daemon's readiness payload when the running
daemon supports it: ready/degraded state, LanceDB and FTS paths, embedding
dimension/provider, reranker mode, and the latest daemon request error id.

Codex `PreCompact` runs the same Simba transcript export path as Claude Code:
the active JSONL transcript is converted to
`~/.claude/transcripts/{sessionId}/transcript.md`, marked
`pending_extraction`, and handed to the RLM digest / episodic consolidation
flow when those engines are enabled.

For raw Codex JSONL sessions under `${CODEX_HOME:-$HOME/.codex}/sessions/`
where `PreCompact` did not run or has not been trusted yet, `simba codex-status
--auto-extract` is an explicit fallback. It uses the newest Codex JSONL
transcript for the current project and runs the same conservative path as
`simba codex-extract --run` when the transcript is pending and the memory daemon
is healthy. Successful runs store memories with the Codex session id as
`sessionSource` and the transcript `cwd` as `projectPath`.
Add `--trace` or set `codex.extraction_trace_enabled=true` to write an
inspectable JSONL sidecar under `.simba/analysis_runs` (or
`codex.extraction_trace_dir`). The trace records candidate evidence, source
spans, heuristic keep decisions, store outcomes, negative lessons for failed
candidates, and final run status.
Run `simba codex-curate --latest` or `simba codex-curate --trace <path>` to turn
one of those traces into an append-only review artifact under
`.simba/curator_runs` (or `codex.curator_report_dir`). Curator reports are
deliberately review-only: they summarize candidate memories, source spans, store
outcomes, negative lessons, and playbook candidates, but never call `/store` or
promote facts into memory. Use `simba codex-curate review <report>` with labels
such as `--accept 0`, `--reject 1`, `--duplicate 2`, `--noisy 3`, or
`--needs-more-evidence 4` to append reviewer decisions to
`<report>.review.jsonl`. Accepted candidates print exact `simba memory store ...`
commands for manual promotion; the curator still does not execute them.

Idempotency is tracked separately from memory duplicate detection:
`${CODEX_HOME:-$HOME/.codex}/simba/extractions.jsonl` is an append-only Simba
ledger keyed by transcript path, session id, project path, and content
fingerprint. The ledger is written only after all store calls are accepted
(`stored`, `superseded`, or `duplicate`). If an active transcript grows, its
fingerprint changes and it becomes pending again; unchanged transcripts are
skipped without hitting `/store`.

Configure the behavior with:

```bash
simba config get codex.auto_extract_on_status
simba config set codex.auto_extract_on_status true
simba config set codex.auto_extract_max_items 15
```

Default install path:

- `${CODEX_HOME:-$HOME/.codex}/skills/simba-onboard/`
- `${CODEX_HOME:-$HOME/.codex}/skills/simba-codex-lifecycle/`

Ask Codex to use:
- `simba-onboard` for project instruction onboarding
- `simba-codex-lifecycle` to enforce `codex-status` / `codex-extract` / `codex-finalize`

## pi Support

Simba runs under [**pi**](https://github.com/earendil-works/pi) (`@earendil-works/pi-coding-agent`) via a thin bundled bridge extension — the same memory loop, no logic duplicated in TypeScript.

A small `simba.ts` extension subscribes to pi's lifecycle events and forwards each
to simba over the daemon's `POST /hook/{event}` endpoint (falling back to the
`simba hook-canonical <event>` CLI when the daemon is down). All recall, ranking,
and rule logic stays in Python; the extension is pure marshalling.

| pi event | simba canonical | What fires |
|----------|-----------------|------------|
| `session_start` | `session_start` | Daemon health + onboarding context |
| `before_agent_start` | `prompt_submit` | Recall relevant memories, inject as a message |
| `tool_call` | `pre_tool` | **Tool gate**: block a forbidden command or silently rewrite a redirect, before the tool runs |
| `agent_end` | `stop` | Capture error patterns / rule signal from the response |
| `session_before_compact` | `pre_compact` | Export the transcript for learning extraction |
| `tool_result` (Billion Context `compress`), `agent_end` (every 4 MB of session growth), `session_shutdown` | `pre_compact` | Export at context boundaries that bypass Pi compaction (Billion Context, Jev). The bridge only hands the request to the daemon and never waits for the export. |

**Transcript exports never block pi.** Context managers such as Billion Context
and Jev keep pi from compacting, so `session_before_compact` alone would almost
never export a session. The bridge also exports after Billion Context's
`compress` tool, whenever the session file has grown 4 MB since the last
export, and at shutdown. Each export is a handoff, not a wait:

- The daemon runs the export on a worker thread and finishes it even after the
  caller disconnects. The bridge waits at most 2 seconds for the handoff.
- A handoff timeout means the daemon already has the request, so the bridge
  does not retry through the CLI (which would export the same file twice).
- Only an unreachable daemon falls back to `simba hook-canonical pre_compact`,
  run as a detached process.
- Compaction, `compress` and growth exports do not wait at all; shutdown waits
  only for the handoff. Pi's session file is append-only, so nothing needs the
  export to finish first.
- The daemon skips a transcript that has not changed since its last export and
  runs one export per session at a time. A 28.8 MB pi session took 0.58 s to
  export and 0.29 s to skip unchanged (measured 2026-11-23).
- `trigger` in the payload says why the export ran. `checkpoint` (growth) and
  `shutdown` keep the rules-signal flag, because the model's context is
  unchanged; compaction and `compress` reset it so CORE is re-injected.

The **tool gate** reuses the same redirect and `TOOL_RULE` rules as Claude Code
and Codex's `PreToolUse` hook. Before a tool runs, simba can **block** a forbidden
command (a redirect deny, or a strong `TOOL_RULE` match — escalated to a hard
block since pi's `tool_call` has no context channel) or **silently rewrite** it
(e.g. the universal `rg -rn` → `rg -n` fix, applied by mutating the tool input in
place — no model round-trip). Context-only injections (recall hints, weak
`TOOL_RULE` warnings) have nowhere to go on `tool_call` and are dropped.

This rounds out the memory loop (recall-on-prompt, capture-on-stop, daemon
health, transcript export) with command-level enforcement. The
pitfall/doctrine gate (which keys on the agent's reasoning) and skill
registration under pi are future work.

**Billion Context.** When Billion Context compresses the context instead of the
host, simba notices its folds at each turn end (bili's plugin `status`
endpoint, or its SQLite store read-only; for Codex, bili's compaction marker in
the rollout) and reacts as it would to a compaction: it re-injects CORE rules
and exports the transcript. CORE rules are also recorded as `[simba]` rules
through bili's `acp_rule` tool, which bili keeps through folds. Learnings from
a bili session come from bili's own summaries of the folded ranges (the first
time simba sees a session, from all of them), extracted in the background with
the host's model, instead of re-reading the transcript.

The first time a session starts with an installed agent (`~/.pi`, `~/.claude`,
`~/.codex`) routing through bili, simba configures bili and says so: "Detected
Billion Context: ran `simba bili setup` automatically ...; run `simba bili
restore` to restore settings." Setup turns on `compress.rules`; simba needs
no API keys, because it extracts from the summaries bili already stores using
each host's own CLI and login. Every key simba changes is recorded with its previous value; `simba bili
restore` reverts exactly those keys. A bili
config with comments (JSONC) is never edited. The context-low notice is skipped while bili
manages a session. Design:
[`docs/adr/2026-11-23-billion-context-adapter.md`](docs/adr/2026-11-23-billion-context-adapter.md).

**Transcripts are extracted in the background.** After an export, simba queues
it and a single background worker extracts it with that host's own CLI and a
small model: pi exports with `pi -p` (`deepseek/deepseek-flash`), Claude Code
exports with `claude -p` (`claude-haiku-5-5`), Codex exports with `codex exec`
(`gpt-6-luna`, reasoning `max`). The model gets no tools, MCP servers or
context files and returns JSON; simba validates it and stores learnings through
`/store`. simba's own hooks are disabled inside these runs
(`SIMBA_HOOKS_DISABLED=1`). Memory stays bounded: the transcript is streamed,
one ~240K-character chunk per model call, one extraction at a time
machine-wide. Only new exports are queued; extract the backlog explicitly:

```bash
simba transcript extract --all --source pi            # pending pi exports
simba transcript extract --session 01a1f0ef --dry-run # print candidates only
simba transcript extract --project /path/to/repo --model deepseek/deepseek-flash
simba config set transcripts.auto_extract false       # stop the background path
```

Design and the reasons behind each choice (no tools, per-host providers, memory
limits, incremental cursor):
[`docs/adr/2026-11-23-headless-transcript-extraction.md`](docs/adr/2026-11-23-headless-transcript-extraction.md).

```bash
simba pi-install            # Write the bridge extension + register it in pi's settings.json
simba pi-install --remove   # Remove the extension and its registration
```

`pi-install` writes the extension to `<pi-agent-home>/extensions/simba.ts` and
registers it in `<pi-agent-home>/settings.json`. The agent home defaults to
`~/.pi/agent` (`simba config set pi.agent_home <path>`); pi's own
`PI_CODING_AGENT_DIR` env var overrides it when set. The extension reads the
daemon URL from `$SIMBA_DAEMON_URL` (default `http://localhost:8741`).

## Workflow

### Setting Up a New Project

```bash
cd ~/src/my-project

# 1. Install simba hooks and skills into this project
simba install

# 2. In Claude Code, run the onboarding skill
/simba-onboard
```

The `/simba-onboard` skill walks you through:
- Reading all your project's markdown files (CLAUDE.md, AGENTS.md, `.claude/**/*.md`)
- Extracting key instructions into categories (constraints, build commands, environment, etc.)
- Generating `.claude/rules/CORE_INSTRUCTIONS.md` with SIMBA marker sections
- Wiring references into CLAUDE.md and AGENTS.md

### Day-to-Day Usage

Once installed, simba works automatically via hooks. No manual steps needed during normal Claude Code sessions.

**What happens on each session:**

1. **SessionStart** — memory daemon auto-starts, tailor context injected, project stats shown
2. **Every prompt** — relevant memories recalled, core rules reinforced, search context injected
3. **Every tool call** — vector DB queried based on Claude's thinking; an optional, one-time notice for large transcripts
4. **Session end** — transcript exported for learning extraction; error patterns captured

### Managing Core Instructions

SIMBA markers (`<!-- BEGIN SIMBA:name -->`) define sections in markdown files that simba can discover, audit, and update.

```bash
# See what markers exist in your project
simba markers list

# Check marker health (stale content, user-defined markers)
simba markers audit

# Update managed sections with latest templates
simba markers update

# Convert old markers (NEURON:*, CORE, etc.) to SIMBA format
simba markers migrate
```

Edit `.claude/rules/CORE_INSTRUCTIONS.md` directly to refine rules. Marker sections are preserved — simba only touches content between its own `<!-- BEGIN SIMBA:* -->` tags.

### Configuring Simba

```bash
# See all configurable settings
simba config list

# Adjust memory recall sensitivity
simba config set memory.min_similarity 0.40

# Use a custom port for the daemon
simba config set memory.port 9000

# Set a global default (applies to all projects)
simba config set --global memory.max_results 5

# View effective config (local > global > defaults)
simba config show
```

### Global vs Per-Project Install

| Scope | Command | Settings File | Skills Dir |
|-------|---------|---------------|------------|
| Project | `simba install` | `.claude/settings.local.json` | `.claude/skills/` |
| Global | `simba install --global` | `~/.claude/settings.json` | `~/.claude/skills/` |

Per-project is the default. Use global when you want simba active in every Claude Code session regardless of project.

## What It Does

Simba hooks into the Claude Code **and** Codex lifecycle events to provide persistent context across sessions (see [Codex Support](#codex-support) for the Codex event mapping):

| Hook | Purpose |
|------|---------|
| **SessionStart** | Start memory daemon, inject tailor context, show project memory stats |
| **UserPromptSubmit** | Recall semantic memories, reinforce CLAUDE.md core rules, inject search context |
| **PreToolUse** | Query semantic memory based on Claude's thinking; warn when context is low |
| **PostToolUse** | Track file reads, edits, searches, and commands in an activity log |
| **PreCompact** | Export transcript to disk before context compaction |
| **Stop** | Check for rule compliance signal, capture errors from final transcript |
| **PermissionRequest** *(Codex only)* | Deny Bash/`apply_patch`/MCP calls that match a high-confidence TOOL_RULE memory |

## Capabilities — what's on by default

Every capability is a `simba config` lever (`simba config set <section>.<key>`). **✅ = on by default** (active in the shipped daemon); **⬜ = off by default**. Nothing is off arbitrarily — each off lever is *measured-negative*, *no-op until wired*, or *shipped-but-awaiting its own A/B* (noted inline). Graduation rule: a daemon lever **measured** (real, attributed, re-runnable A/B) to reach SoTA-or-at-par flips to on in the same change; eval/answerer (reader/judge) levers live in bench config and never ship as daemon defaults.

### Recall pipeline (`memory.*`) — applied in order on every recall

| | Capability | Key | What it does |
|---|---|---|---|
| ✅ | Hybrid recall | `hybrid_enabled` | Vector arm + BM25 keyword arm fused via RRF (`rrf_k=20`). |
| ✅ | Intent-aware floor | `intent_aware` | Picks the cosine floor from query shape (precise 0.35 / broad 0.28). |
| ✅ | HyDE expansion | `expansion_enabled` | 2nd vector arm over the focused-term string (`hyde_mode=keyword`). |
| ✅ | Count-depth | `count_depth_enabled` | Counting queries widen to pool 80 / context 40, rerank skipped. |
| ✅ | Aggregation-depth | `aggregation_depth_enabled` | Multi-session/aggregation queries widen to 80/80. |
| ✅ | Entropy exact-boost | `recall_exact_boost_enabled` | Rare/identifier query tokens boost verbatim matches (fixes trigram collisions on error codes/symbols/paths). |
| ✅ | Composite rescore | `scoring_enabled` | Blends RRF relevance + recency + importance + strength after fusion. |
| ✅ | Cross-encoder reranker | `reranker_mode` = `cross-encoder` | bge-reranker-v2-m3 GGUF pass; `rerank_intent_gating` skips shapes it harms. |
| ✅ | LLM reranker | `llm_rerank_enabled` | Async, off-hot-path relevance pass, cached by (query, set). |
| ⬜ | Abstention gate | `recall_reject_enabled` | Suppress recall when the top candidate is weak. *Measured net-harmful.* |
| ⬜ | Score-adaptive truncation | `recall_token_budget` (0) | Token-budgeted prefix vs fixed count. *Measured redundant for accuracy.* |
| ⬜ | Entity-bridge multi-hop | `entity_bridge_enabled` | Fold shared-entity neighbors as a 3rd arm. *No-op until an index is wired.* |
| ⬜ | Retrieval-time GraphRAG | `kg_ppr_enabled` | Fold PPR-ranked KG neighbors. *No-op until a KG is wired; marginal ceiling.* |

### Write & storage hygiene (`memory.*`)

| | Capability | Key | What it does |
|---|---|---|---|
| ✅ | Supersession | `supersede_enabled` | Append lineage for same-type near-duplicates; trust gate can require confirmation. |
| ✅ | Decay + reinforcement + feedback | `decay_enabled` | Strength decays over time; access reinforces; outcome feedback nudges. |
| ✅ | Dormant filter | `dormant_filter_enabled` | Exclude decayed-out memories from recall. |
| ✅ | TOOL_RULE hygiene | `hygiene_scheduler_enabled` | Expire stale tool-rule memories (`tool_rule_max_age_days=30`). |
| ⬜ | Dimensional tagging | `dimensions_enabled` | Append a parseable time/keyword blob for field-filtered aggregation (DimMem). *Gated on date extraction.* |
| ⬜ | Continuous extraction | `continuous_extraction_enabled` | Per-turn incremental extraction. *Ships rails only; worker behind an evaluator.* |
| ⬜ | Arousal-modulated decay | `arousal_decay_enabled` | Importance-scaled decay rate. *No-op (×1.0) until measured.* |

### Conflict & enforcement

| | Capability | Key | What it does |
|---|---|---|---|
| ✅ | Conflict surfacing | `memory.conflict_surfacing_enabled` | Detect a real contradiction among recalled memories → emit a name-it directive (pairwise). |
| ✅ | Write-time conflict engine | `memory.conflict_detect_on_write` | Detect conflicts at store-time, persist with replayable judge-log decisions, read at recall. Default-off for measurement. |
| ⬜ | Recall re-check | `memory.conflict_recall_recheck` | Query-aware precision filter over stored candidate conflicts. |
| ⬜ | Pitfall/doctrine gate | `hooks.pitfall_gate_enabled` | Fire a FAILURE/PREFERENCE/GOTCHA scar as a STOP directive when a pending move matches it. *Awaiting its behavioral A/B.* |

### Lifecycle, hooks & subsystems

| | Capability | Key | What it does |
|---|---|---|---|
| ✅ | Tool-rule warnings | `hooks.rule_check_enabled` | PreToolUse: warn when a tool call matches a learned failure. |
| ✅ | Tool-call redirect | `hooks.redirect_enabled` (`redirect_mode=deny`) | Steer bare commands to better tooling (`python`→`uv run`, …). |
| ✅ | Auto-learn from failures | `hooks.auto_learn_from_failures` | PostToolUse: record tool failures as rules (probe/reader/exit-code guards on). |
| ⬜ | Retrieval triage | `hooks.recall_triage_enabled` | Default-off UserPromptSubmit classifier that skips recall/RAG only for narrow self-contained prompts; uncertain still retrieves. |
| ✅ | Recall-query cleaning | `hooks.recall_query_clean_enabled` | Strips `<system-reminder>`, the task-notification envelope, the 🦁☑ line, `[✓ rules]` and `[simba: …]` footers from the text prompt recall and Stop reasoning-verify embed. Boilerplate-only text skips recall. |
| ✅ | Permission deny *(Codex)* | `hooks.permission_check_enabled` | Deny a proposed call matching a high-confidence rule. |
| ⬜ | Codex raw-transcript fallback | `codex.auto_extract_on_status` | Optional `codex-status` fallback stores learnings from pending Codex JSONL transcripts and records an append-only extraction ledger. |
| ⬜ | Codex extraction trace | `codex.extraction_trace_enabled` | Optional JSONL sidecar for replaying raw-transcript candidates, evidence, keep decisions, and store results. |
| ⬜ | Codex trace curator | `codex.curator_report_dir` | Review-only markdown/JSON reports plus append-only reviewer labels over extraction traces; no memory writes or hook-context injection. |
| ✅ | Guardian | `guardian.core_injection_mode` | Re-inject `SIMBA:core` rule blocks every prompt / after compaction; `capsule` mode injects a compact compiled reminder. |
| ✅ | Reflection | `reflection.enabled` | Background pattern/reflection extraction (scheduler on, project-scoped). |
| ✅ | Episodic consolidation | `episodes.enabled` | Consolidate episodes (auto on PreCompact). |
| ✅ | Sync extraction | `sync.llm_extract_enabled` | Background LLM extraction in the sync scheduler. |
| ✅ | KG entity resolution | `kg.entity_resolution_enabled` | Resolve/merge entities in the knowledge graph. |
| ✅ | Neuron reasoning | `neuron.enabled` | Datalog/Z3 ops: derive / verify / revise / distill / induce. |
| ✅ | RLM pointers | `rlm.inject_pointers` | Inject lossless-transcript pointers on recall (`engine_model=haiku`). |
| ⬜ | RLM extraction validation | `rlm.extraction_validation_enabled` | Write-time grounding gate (Eywa). |
| ⬜ | Neuron resolution ops / judge log | `neuron.resolution_ops_enabled`, `neuron.judge_log_enabled` | Extra neuron ops + judge logging. |

**Eval/answerer levers** are off by default and live in **bench config**, not the daemon: `eval.ircot_enabled`, `eval.llm_rerank_enabled_eval`, `eval.scoring_enabled_eval`, `eval.expansion_enabled_eval`, `eval.corpus_doctor.enabled`.

## Memory Daemon

FastAPI server backed by LanceDB for vector storage. Supports two embedding backends.

### In-process mode (default)

Loads a GGUF model via llama-cpp-python (>= 0.3.38; with uv, the upstream prebuilt wheel: Metal on Apple-silicon macOS, CPU on Linux/Windows. `pip install simba-ai[embed]` and Intel macOS build the PyPI sdist; on macOS that build may need `CC=/usr/bin/clang CXX=/usr/bin/clang++` if CMake picks Homebrew llvm). No external services needed. The model (Nemotron-3-Embed-1B Q8_0, ~1.2 GB, 2048-d) auto-downloads from Hugging Face on first startup. `memory.embed_n_ctx` (default 4096) bounds the context: Nemotron's 262k training context would otherwise allocate ~17.6 GB.

```bash
simba server                                    # Default — auto-downloads Nemotron-3-Embed-1B
simba server --model-path /path/to/model.gguf   # Use a local GGUF file
simba server --n-gpu-layers 0                   # CPU-only mode
simba server --port 9000 --db-path /path/to/db  # Custom port and database
```

### External server mode

Delegates embedding to an external OpenAI-compatible server.

```bash
simba server --embed-url http://localhost:8080
```

Works with llama-cpp-python server, vLLM, text-embeddings-inference, or any OpenAI-compatible endpoint.

### Swapping the embedder

The embedder is fully `simba config`-driven (`embed_provider`, `model_repo`/`model_file`/`embedding_dims`, and the per-model task prefixes). Backends: `gguf` (in-process, default), `http` (`embed_url`), or `llm-cli` (`llm embed`; note: only as local as the chosen `llm` model — cloud models cross the no-external-service line). Example — switch to **Qwen3-Embedding-0.6B**:

```bash
simba config set memory.model_repo Qwen/Qwen3-Embedding-0.6B-GGUF
simba config set memory.model_file Qwen3-Embedding-0.6B-Q8_0.gguf
simba config set memory.embedding_dims 1024
simba config set memory.embed_doc_prefix ""
simba config set memory.embed_query_prefix "Instruct: Given a query, retrieve relevant memories
Query: "
# restart the daemon (loads the new model), then rebuild the corpus at the new dim:
simba memory reembed
```

A dimension change requires re-embedding the whole corpus — that's `simba memory reembed` (explicit, never automatic). It is all-or-nothing: any row that fails to embed aborts with the table untouched, and on success the previous rows are kept in a `memories_backup_<UTC timestamp>` table. **Measure before you switch:** `simba eval embedders run` scores candidates on LoCoMo + LongMemEval-S (dense and Simba-pipeline arms, with reference and in-process checks); see [docs/embedder-bakeoff.md](docs/embedder-bakeoff.md), which also holds the 2026-11-23 results. The default is **Nemotron-3-Embed-1B** since 2026-11-24: against the previous bge-large-en-v1.5 default it gained LoCoMo dense R@10 +0.043, Simba cold-query pipeline R@3 +0.031 and LongMemEval-S R@10 +0.103 (paired-bootstrap 95% CIs excluding 0), at ~1.5 GB more memory and about half the single-text throughput. Existing stores must run `simba memory reembed` after upgrading.

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/store` | Store a typed memory with embedding |
| POST | `/recall` | Hybrid search over memories (vector + BM25, RRF-fused) |
| POST | `/sync` | Trigger a one-off sync cycle (index + extract) |
| POST | `/reindex` | Rebuild the BM25 keyword mirror from LanceDB |
| GET | `/health` | Health check with model info |
| GET | `/stats` | Memory count and database stats |
| GET | `/list` | List all memories |
| PATCH | `/memory/:id` | Update a memory's `projectPath` / `sessionSource` |
| DELETE | `/memory/:id` | Delete a specific memory |

### Hybrid recall (BM25 + vector)

`/recall` fuses two arms with [Reciprocal Rank Fusion](https://en.wikipedia.org/wiki/Learning_to_rank) (RRF):

- a **vector arm** — LanceDB cosine similarity (gated by `memory.min_similarity`), and
- a **keyword arm** — a SQLite FTS5 `bm25`/`trigram` index that catches exact
  identifiers and literal strings the embedding under-ranks. It is *not*
  cosine-gated, so it also widens coverage.
- an optional **anticipated-query arm** — SQLite FTS5 over append-only future
  query phrasings, folded into RRF only when
  `memory.anticipated_query_recall_enabled` is enabled for measurement.

The keyword index is a **derived mirror** at `<db-path>/memory_fts.db`, kept in
sync by the daemon on store/delete/patch and rebuilt from LanceDB on startup (or
on demand via `simba memory reindex`). It is fully fail-safe: any keyword-arm
error degrades recall to vector-only, and `memory.hybrid_enabled false` forces
the pure-vector path. Scoping is strict — the keyword arm never surfaces another
project's memories.

```bash
simba config set memory.hybrid_enabled true   # on by default
simba config set memory.rrf_k 60              # RRF rank constant
simba config set memory.fts_candidate_pool 20 # candidates pulled per arm
simba config set memory.fts_tokenize trigram  # trigram | porter | unicode61
simba config set memory.vector_weight 1.0     # RRF weight, vector arm
simba config set memory.keyword_weight 1.0    # RRF weight, keyword arm
simba config set memory.anticipated_query_recall_enabled true
                                               # opt-in anticipated-query arm
simba memory reindex                          # rebuild the keyword mirror
simba memory compact                          # inspect LanceDB storage bloat
simba memory compact --run --older-than 24h   # prune old LanceDB versions
```

The LanceDB vector store is also derived storage. If `<db-path>/memories.lance`
gets much larger than the live table bytes, run `simba memory compact` first; it
reports rows, live bytes, on-disk bytes, retained versions, and fragments without
mutating anything. `--run` calls LanceDB optimize with the retention window
passed via `--older-than` (default `24h`) and does not delete memory rows.

### Query intelligence

Before fusing the arms, `/recall` adapts to the query — all LLM-free, so it runs
inside hooks with no extra model call:

- **Intent-aware breadth** — a lightweight, marker-based classifier tags each
  query `broad` (aggregation / history / exploration) or `precise` (point fact).
  Broad queries lower the cosine floor (`min_similarity_broad`) **and** widen the
  result count and candidate pool (`max_results_broad` / `fts_candidate_pool_broad`);
  precise queries keep the strict defaults. An explicit client `minSimilarity` /
  `maxResults` always wins.
- **Entity-biased keyword arm** — the keyword arm is fed a small set of
  high-signal terms (identifiers, paths, proper nouns), capped at `fts_max_terms`,
  instead of the whole query. This stops a long thinking block from OR-ing
  hundreds of tokens into bm25 and matching almost everything.
- **Recency-labeled injection** — recalled memories are annotated with their
  `created` date and the most-recently-created one is flagged `recency="newest"`,
  so the model can prefer fresher facts when two memories conflict (the relevance
  order itself is untouched).
- **Multi-arm HyDE** — with `memory.expansion_enabled` (on by default), a **second
  vector arm** embeds the focused-term string as its own query and is fused into
  RRF alongside the full-query vector arm and the keyword arm. It often nails
  identifiers/entities the full-query embedding blurs, at the cost of one extra
  embed per recall.

```bash
simba config set memory.intent_aware true           # adapt breadth to query intent
simba config set memory.min_similarity_broad 0.28   # cosine floor for broad queries
simba config set memory.max_results_broad 8         # results returned for broad queries
simba config set memory.fts_candidate_pool_broad 40 # RRF candidate pool for broad queries
simba config set memory.fts_max_terms 12            # cap on high-signal keyword-arm terms
simba config set memory.expansion_enabled true      # 2nd HyDE vector arm (opt-in)
```

### Supersession on store

By default `/store` rejects an exact duplicate (cosine ≥ `duplicate_threshold`,
0.92). With **`memory.supersede_enabled`** on, a *near*-duplicate of the **same
type and project** — similarity in `[supersede_threshold, duplicate_threshold)` —
appends a supersession audit event and demotes the older row at recall with
`supersededBy`; the old LanceDB/FTS rows remain inspectable. The trust gate
prevents weak automatic evidence from silently replacing stronger
`user_stated` / `agreed_upon` knowledge: low-trust replacements return
`{"status": "pending_confirmation", "pendingSupersessionId": ...}` and show only
as pending diagnostics until confirmed.

```bash
simba config set memory.supersede_enabled false   # keep every near-dupe instead
simba config set memory.supersede_threshold 0.85  # band floor (below duplicate_threshold)
simba memory supersession confirm 123             # activate pending replacement
simba memory supersession reject 123              # keep older memory active
```

### Composite scoring (recency + importance)

RRF orders purely by relevance. With **`memory.scoring_enabled`** on, a post-fusion step blends that relevance with **recency** (exponential decay on `createdAt`) and **importance** (the stored `confidence`) so the freshest / most-trusted memory wins a near-tie — the [Generative Agents](https://arxiv.org/abs/2304.03442) retrieval idea. Relevance stays **dominant**: recency/importance are tie-breakers, never the sole signal (a recency-only ranker just returns the newest memory regardless of the query).

```bash
simba config set memory.scoring_enabled true        # opt in to the measured blend
simba config set memory.score_weight_recency 0.5    # tie-breaker weights (defaults shown)
simba config set memory.score_weight_importance 0.3
simba config set memory.recency_halflife_days 90
```

Measured with the eval harness (live embedder): on the time-sensitive `simba-temporal` set — each query's answer is the *fresh* version of a near-duplicate fact — scoring lifts **recall@1 from 0.63 → 1.00** (MRR 0.81 → 1.00); on the general `simba-seed` set (uniform dates) it is an exact **no-op**. On by default (experimental).

### LLM reranker, extraction & providers

Simba can call an LLM for two memory tasks via a small **CLI-backed client** (`simba.llm`) — no SDK dependency, fully `simba config`-driven, and **fail-open** (any error degrades to the non-LLM path):

- **Reranker** (`memory.llm_rerank_enabled`) — the cross-encoder's role: after RRF + composite scoring, the LLM re-orders the candidate pool by relevance before truncation. Measured on `simba-seed` with `claude`/haiku it lifts **recall@1 0.71 → 0.90** and **MRR 0.90 → 1.00**, fixing exactly the confusable cases dense recall missed. **Non-blocking in the daemon:** reranking can't be precomputed like sync (it's query-specific), so recall serves the fast RRF+composite order *immediately* and reranks **off the hot path**, caching the result by (query, candidate-set) — a recurring query/candidate-set is then served the reranked order with no LLM call. So novel queries pay no latency (and get the fast order); recurring ones get the rerank for free. Set **`memory.llm_rerank_mode=sync`** to instead block on the rerank every recall (useful for testing/measuring a model live — at the cost of latency on every hook). The eval harness / explicit CLI recall always use the **synchronous** path (no cache) so they measure the rerank ceiling.
- **Write-time conflict detection** (`memory.conflict_detect_on_write`, default off) — on `/store`, the new memory is compared with nearest neighbors, judge decisions are appended to `.simba/simba.db` in `memory_judge_log`, and confirmed conflicts are persisted in `memory_conflicts` for read-time surfacing. The judge log records input memory ids, strategy, winner/loser ids, judge/model identity, prompt/config hashes, and time; retries reuse the logged decision instead of asking the judge again.
- **Extraction** (`sync.extract_strategy`, default `llm+regex`) — the **primary KG feed**: for every new memory the LLM extracts typed `(subject, predicate, object)` triples (reusing the project's existing entity vocabulary), unioned with the regex heuristics and canonicalized via entity resolution on write. So the bitemporal / entity-res / multi-hop KG is richly fed instead of "schema ahead of data." Runs in the background sync pipeline (not the hot path), bounded by `sync.llm_extract_max_per_cycle` so the first backlog sweep stays cheap; degrades to regex-only when no provider. Set `extract_strategy` to `regex` or `llm` to change the mix.

Providers (`llm.provider`): `claude-cli`, `llm-cli` (cloud); **100% local** `llama-cli` (llama.cpp) / `mlx-lm` (Apple MLX), set `llm.model_path`. Those CLIs **reload the model every call**, so for repeated calls (the reranker, LLM-judged eval) prefer a **persistent OpenAI-compatible server** that loads once: `mlx-server` (Apple Silicon, auto-spawned) / `llama-server` (llama.cpp, cross-platform/CUDA, auto-spawned) / `openai-http` (any running Ollama / llama.cpp / vLLM — local or a **remote GPU box**). All three set `llm.base_url`; drive any other server via `llm.serve_cmd`. See [`docs/eval-remote-gpu.md`](docs/eval-remote-gpu.md). A DeepSeek-style backend works via `llm.base_url` (claude-cli) or the `llm` CLI.

```bash
# claude-cli | llm-cli | llama-cli | mlx-lm | mlx-server | llama-server | openai-http | none
simba config set llm.provider llm-cli            # pick a backend
simba config set llm.model deepseek-chat         # model name the chosen CLI/server expects
simba config set llm.thinking xhigh              # reasoning-effort hint (best-effort)
simba config set llm.model_path ~/models/q.gguf  # for llama-cli / mlx-lm (100% local)
simba config set llm.provider openai-http        # persistent server: also set llm.base_url (see docs/eval-remote-gpu.md)
simba config set llm.provider none               # disable all LLM features
```

> **Experimental defaults:** simba now ships with its experimental features **on by default** — composite scoring, multi-arm HyDE, supersession, entity resolution, RLM pointer injection + autonomous engine, LLM extraction, and the LLM reranker. The LLM features need a working `llm.provider`/`rlm.engine` (default `claude-cli`); point them at a fast/cheap or local model, or set the relevant flag (or `llm.provider none`) to dial back cost/latency.

## Eval — Recall Benchmark

Recall quality used to be unmeasured — every ranking change was a guess. The eval harness fixes that: it scores the **real** recall stack (`plan_recall` → `hybrid_search` → RRF, the exact path `/recall` uses) against a curated dataset and reports standard IR metrics.

```bash
simba eval run                          # score the bundled simba-seed dataset
simba eval run --dataset temporal       # a bundled dataset by name
simba eval run --dataset path/to.json   # a custom dataset by path
simba eval run --split test             # score only the held-out test split
simba eval run --ks 1,3,5 --json        # custom cutoffs / machine-readable

# Build a benchmark from your REAL corpus (LLM-generated queries, real distractors):
simba eval build --n 50 --out real.json   # samples memories, makes a question per one
simba eval run --dataset real.json --split test
```

- **Metrics**: `recall@k`, `precision@k`, `hit@k`, `ndcg@k`, and `mrr` (means over cases); the text report also lists the worst cases by MRR so failures are visible, not averaged away.
- **In-process & non-invasive**: the harness builds a throwaway LanceDB table + FTS mirror from the dataset corpus — it never touches your real memory store — and embeds with the same local GGUF model as production.
- **Dataset format** — one JSON file: `{"corpus": [{id, content, type}...], "cases": [{id, query, relevant_ids}...]}`. Loading validates that every `relevant_id` resolves and corpus ids are unique, so a typo fails loudly instead of silently scoring zero.
- **Bundled datasets**: `simba-seed` is deliberately hard (tight clusters that share an entity but differ in the fact, adversarial keyword-overlap distractors, broad multi-relevant aggregation cases) — a perfect score would mean the dataset is too easy, not that recall is solved. `simba-temporal` pairs each fact with the stale version it superseded, to measure recency/importance scoring.
- **Real-corpus builder** (`simba eval build`): samples your actual memories and asks the LLM to write a natural question each one answers — the source memory is the gold, the rest of the sample are real distractors. This measures recall on real content with non-author-biased queries, instead of small synthetic sets that saturate.
- **Held-out split**: every case is deterministically assigned to `dev` or `test` (stable hash of its id, unless it pins `"split"`). Tune on `--split dev`, report on `--split test`, so tuning can't silently overfit the number you quote.

Config: `eval.ks` (default `1,3,5,10`) and `eval.dataset` (empty ⇒ bundled seed), both via `simba config`.

### External benchmarks (LoCoMo · LongMemEval · HotpotQA · HaluMem)

Beyond the bundled sets, simba scores the same recall stack against published datasets — plus an LLM-judged QA layer and a hallucination eval:

```bash
simba eval bench locomo --qa --per 30          # recall@k + LLM-judged QA on LoCoMo
simba eval bench longmemeval --qa --abstention # + abstention accuracy
simba eval bench hotpotqa                       # fullwiki multi-hop recall
simba eval bench subtlememory --compare-readback # retrieval vs exact-session ceiling
simba eval bench subtlememory --driver-report .simba/eval/subtle-driver.json
simba eval bench subtlememory --driver-loop .simba/eval/subtle-loop.json
simba eval triage                            # UserPromptSubmit recall-triage gate
simba eval ambiguity                         # executable ambiguity smoke cases
simba eval ambiguity --backend souffle       # optional solver checker
simba eval ambiguity --generate python       # LLM writes executable code, then run it
simba eval halumem --user-num 5                 # HaluMem: operation-level memory-hallucination
simba eval leaderboard                          # render BENCHMARKS.md from results.jsonl
```

- **HaluMem** measures *not surfacing wrong/stale memories* (correct / hallucination / omission + boundary abstention) — the inverse of recall@k, the eval where forgetting / supersession can finally show value. It feeds a recency-annotated context (mirroring what the daemon injects); the decisive lever for the temporal categories is recency-aware retrieval, not forgetting.
- **SubtleMemory readback comparison** (`--compare-readback`) records an exact-session ceiling beside normal recall. This splits "semantic retrieval missed the right transcript" from "the right transcript is available but answer synthesis collapsed the relation," and calls out gold-width effects where a target session has more turns than `k`.
- **SubtleMemory driver reports** (`--driver-report PATH`) write per-case JSON diagnostics (`no_session_hit`, `partial_session_hit`, `session_content_gap`, `matched_readback_at_k`) and a summary recommendation. The first measured lever from this loop is default-off same-session expansion: `memory.session_expansion_enabled`.
- **SubtleMemory driver loop** (`--driver-loop PATH`) runs baseline plus the built-in same-session expansion sweep in-process, writes a comparison artifact, picks the winner by contradictory `recall@10`, emits a promotion gate with recall/MRR guard checks, and does not mutate persistent config.
- **Recall triage eval** (`simba eval triage`) checks the default-off UserPromptSubmit retrieval classifier against a small prompt fixture. The current gate requires zero false negatives; `--path CASES.jsonl` lets dogfood prompts extend the fixture without code changes.
- **Executable ambiguity eval** (`simba eval ambiguity`) checks structured-data
  questions where vague language should produce an answer space. The default
  path is a deterministic Python oracle. `--backend souffle|clingo` runs optional
  external checkers when installed, and `--generate python|souffle|clingo` asks
  the configured LLM to write the executable artifact before Simba runs it.
- **Anticipated-query recall gate** uses the regular eval adapter with corpus
  `anticipated_queries`: baseline must miss only the paraphrase-covered case,
  the opt-in arm must recover it, and ordinary content-query top hits must not
  regress before default-on promotion.
- **Eval LLM serving is config-driven** and can run on a remote GPU box — `mlx-server` / `llama-server` / `openai-http`; see [`docs/eval-remote-gpu.md`](docs/eval-remote-gpu.md). The answerer and judge are separate models (no self-grading) and recorded in each result.
- **Multi-hop instruments (default-OFF, measured)**: entity-bridge (`memory.entity_bridge_enabled`, the one mechanism with a positive external signal) and Track B retrieval-time GraphRAG (`memory.kg_ppr_enabled`, a measured negative kept as an instrument). Both fold a third graph arm into recall before rescore; off until a proven in-repo delta.
- Every run appends to `.simba/eval/results.jsonl` (git SHA + config snapshot, incl. answerer/judge model, plus a compact provenance block with dataset hash, config hash, model identities, and excluded/abstained/contaminated counts) and feeds `simba eval leaderboard` → the committed `BENCHMARKS.md`.

### Where simba stands — measured, on one axis (not a leaderboard SoTA claim)

The honest position from a **same-axis** program (one answerer + one judge for *every* system, so only the memory system varies): simba is **competitive-with / ahead-of the OSS baselines we could run, robust to a weaker LLM and to a real distractor haystack, and gradeable as GPT-4o-equivalent — but a demonstrated leaderboard SoTA is _unproven_, and we don't claim it.**

**Protocol.** Answerer = `deepseek-v4-flash`, judge = `deepseek-v4-pro` (a *different* model — no self-grading), identical question set + gold for every system.

| simba (deepseek-v4 axis) | recall@5 | QA |
|---|---|---|
| LoCoMo (n=122, stratified) | 0.61 | **0.426** |
| LongMemEval-oracle (n=180) | 0.82 | 0.644 |
| LongMemEval-**s**, real haystack (n=30, ~498 turns/q) | 0.78 | **0.567** |

The oracle→real-haystack drop is only **−0.04 recall@5 / −0.08 QA** — retrieval holds up against hundreds of distractor sessions, not a collapse.

- **Same-axis head-to-head (LoCoMo QA, identical 122 cases/answerer/judge):** simba **0.426** vs **mem0-OSS ~0.09** vs **letta = could-not-reproduce** (v0.16.8 runtime is Postgres-only). The simba-vs-mem0 gap is **architecture robustness**, not a ceiling win: simba *stores raw* and reads at answer time, so it survives a substituted LLM; mem0 *extracts facts at store time*, which collapses off a GPT-4-class extractor (its published ~0.66 used the hosted Platform + GPT-4).
- **Validity check 1 — the judge ≈ GPT-4o.** On 122 LoCoMo triples, `deepseek-v4-pro` and GPT-4o agree **98.4%** (Cohen's κ = 0.90) with *zero net bias* — so these numbers grade as GPT-4o-equivalent (GPT-4o is the judge behind the public leaderboards).
- **Validity check 2 — the answerer choice is non-penalizing.** Swapping the answerer `deepseek-v4-flash` → `gpt-4o` (same retrieval, same judge, same cases) moves LoCoMo QA **0.38 → 0.31** (Δ −0.07, McNemar p≈0.15 — *not significant*): deepseek-v4 ≈ gpt-4o as answerer, so the deepseek-based numbers don't understate simba.
- **What we cannot claim, and why.** The published leaderboards (mem0 ~66%, Zep, ReMe ~86) ran those systems in their **real configs** (hosted graph/rerank + GPT-4-class), not the bare OSS stacks we reproduced — so simba's 0.43 is **not** directly comparable to a published 0.66. The judge and answerer axes are bridged; the remaining gap is the **system stack**, which would need reproducing each baseline in its real config.
- **A measured weakness — found, attacked, and (half) fixed.** On **SubtleMemory** (relational/contradiction eval) simba originally surfaced an unresolved contradiction **0/20**: the answerer silently picks a side. Diagnosis split the failure in two — in ~50% of cases both conflicting memories *are* retrieved and the collapse is answer-time; in the rest the counterpart is never co-retrieved. The answer-time half is now shipped (default-on since 0.7.0): **pairwise conflict detection + a directive that names the conflict** takes the both-sides slice **0.111 → 0.944** (overall contradictory 0.083 → 0.528) with a net-positive harm check. The cheap-substitute routes were measured dead ends (NLI cross-encoders saturate on dialogue turns; query-time embedding nomination loses to exhaustive pairwise), and the co-retrieval half points at write-time detection (the conflicting counterpart sits in a new memory's top-5 neighbors 92% of the time) — built, default-off, pending end-to-end measurement. Full arc: [`docs/plans/14`](docs/plans/14-answer-time-conflict-surfacing.md).

Full methodology + numbers: [`docs/plans/11-sota-comparison.md`](docs/plans/11-sota-comparison.md) and [`docs/plans/13-sota-stepc-verdict.md`](docs/plans/13-sota-stepc-verdict.md). The honesty rule throughout: tune on dev, report on test, never tune to the number, and report flat/negative results.

### A road not taken — the write-time fact-index (and why store-raw won)

Counting/aggregation ("how many Korean restaurants have I tried?") is simba's hardest case, so we built and measured an alternative to fixing it: a **write-time atomic-fact index** (the archived `feat/fact-index` branch — default-off, unwired, never landed). Instead of relying on raw memories, a *structuring* LLM extraction would pull every atomic dated fact into a table keyed by canonical entity (`{entity, content, date}`), and answer-time lookup would return the **complete** entity cluster — not a top-k slice — so the answerer sees every member of the class.

It didn't pay off, and the measurements say why:

- **Extraction wasn't the wall.** The store + structuring extraction validated cleanly (~104 atomic dated facts per question).
- **The lookup was the wrong shape.** Entity-cluster lookup is class-vs-instance mismatched: the extractor tags *specific instances* ("black jeans", "boots") while a count asks about a *class* ("clothing items") that matches no single cluster — 3 of 4 count queries missed.
- **The deeper reason it can't work in general.** Across a six-probe arc, structured extraction lost to **store-raw + answer-time reasoning** on oracle. A count's notion of *"what counts as one thing"* (visits? named places? cuisines?) is a **query-supplied equivalence relation** — created by the question, often not even present in the source until asked — so it **cannot be pre-materialized at write time**. Only *latest/state* facts have a query-independent identity worth canonicalizing.

**What actually fixed counting was simpler, and it's what shipped.** A failure-mode debugger (`candidate_generation | reranking | reasoning`) localized count misses to *candidate generation*, not ranking: `pool_complete@20 ≈ 0.50` — half the gold never enters a width-20 pool, and a reranker can't recover what retrieval never fetched. Counting is **recall-breadth-bound**, so the fix is to **widen the first-stage pool** for count queries (intent-aware candidate depth, in `memory` config): `pool_complete@20 0.40 → @80 1.00`, count answer accuracy `0.40 → 0.56` — no separate fact table, no extraction, no class-vs-instance trap. **Store-raw + retrieval breadth beat extract-into-a-side-index.** The same debugger also showed the reranker is *pointwise* and harms multi-evidence temporal, which is why reranking is now an intent-gated router decision rather than a global flag (see [`docs/plans/22-reranker-backends.md`](docs/plans/22-reranker-backends.md)).

## Neuron — Neuro-Symbolic Logic Server

Neuron is an MCP (Model Context Protocol) server that gives Claude Code access to formal verification tools (Z3 theorem prover, Souffle Datalog) and a truth database.

### Setup

```bash
# Register the MCP server with Claude Code
simba neuron install
```

### MCP Tools

Neuron exposes verification + knowledge-graph tools via the Model Context Protocol (plus 6 RLM recall tools — see [RLM](#rlm--lossless-transcript-recall) below):

| Tool | Purpose |
|------|---------|
| `verify_z3` | Execute a Z3 proof script in an isolated process |
| `analyze_datalog` | Run a Souffle Datalog analysis program |
| `truth_add` | Record a proven fact into the Truth DB (SQLite) |
| `truth_query` | Query the Truth DB for existing proven facts |
| `kg_add` | Insert an open temporal edge (subject/predicate/object + optional `occurred_at`) |
| `kg_query` | FTS/bm25 + bitemporal query (`as_of`, `occurred_after`/`occurred_before`, `expand_hops`) |
| `kg_neighbors` | Multi-hop BFS traversal from an entity (`depth`, `direction`) |
| `kg_invalidate` | Close matching open edges (stamp `valid_to`) |

### Temporal knowledge graph (bitemporal)

The KG (`.simba/simba.db`, `kg_edges` + an FTS5/bm25 mirror) stores facts as
subject–predicate–object triples on **two independent time axes**:

- **Belief time** — `valid_from` / `valid_to`: when the fact was on record.
  `kg_query(as_of=…)` snapshots it; an edge with `valid_to = NULL` is currently
  valid, and `kg_invalidate` closes it.
- **Event time** — `occurred_at`: when the fact was true in the world. Populated
  from narrative dates during fact extraction (e.g. "shipped March 5, 2024" or
  "yesterday" resolved against the memory's timestamp) and bounded with
  `kg_query(occurred_after=…, occurred_before=…)`.

`kg_edges` supersedes the legacy `proven_facts` table (migrated automatically on
first connect). `simba db facts` lists currently-valid edges, printing the
`occurred:` event date when known.

#### Entity resolution

Without resolution the graph fragments: `GITHUB_TOKEN`, `github_token`, and `the GITHUB_TOKEN` become three separate nodes. With **`kg.entity_resolution_enabled`** on, `kg_add` canonicalizes each subject/object against the entities **already in the same project** (case, articles, quotes, possessives, and trailing punctuation are normalized — code identifiers keep their underscores, so `github_token` and `github token` stay distinct). Resolution is **project-scoped**, so nodes never merge across repos. A surface-form variant collapses to the canonical name first seen.

```bash
simba config set kg.entity_resolution_enabled true   # collapse surface variants (opt-in)
```

The normalization layer (`kg/entities.py`) also exposes `resolve(name, existing, embed=…)` for **synonym** merges that don't share a normalized key (`Bob` ⇄ `Robert`) via embedding similarity — used by callers that have an embedder. LLM-based fact extraction (the opt-in `researcher` agent path) is fed the project's existing entity vocabulary so it **reuses** canonical names at the source, complementing the on-write merge.

#### Multi-hop traversal

`kg_query` matches edges directly; `kg_neighbors(entity, depth, direction)` walks the graph **outward** from an entity by breadth-first traversal, returning every edge reachable within `depth` hops (each tagged with its `hop` distance). `direction` is `out` (subject→object), `in`, or `both`. Bitemporal filters apply at **every** hop — a retracted edge cuts off the paths beyond it — and the crawl is project-scoped and bounded by `kg.max_neighbor_edges`. `kg_query(..., expand_hops=N)` composes the two: it returns the directly-matched edges **plus** the connected subgraph within `N` hops, turning a point lookup into multi-hop recall.

```bash
# Run the MCP server directly
simba neuron run --root-dir .
```

## RLM — Lossless Transcript Recall

Simba implements the **Recursive Language Model (RLM)** paradigm ([Zhang et al., arXiv:2512.24601](https://arxiv.org/abs/2512.24601)): rather than cramming a long context into the model, the full text is treated as *external data the agent navigates with code* — `grep`/`peek`/`window` over it, recursing into only the relevant slices.

Simba exports every Claude Code, Codex, and pi session's **full transcript** on
`PreCompact` (to `~/.claude/transcripts/{id}/`). Normally those are mined once
for <=200-char memories and then sit idle. RLM turns them into a **queryable,
lossless store**: a normal vector recall becomes a *pointer* into the full
transcript (every memory carries its `sessionSource`), and the agent navigates
the original text to reconstruct exactly what happened — no information loss
from summarization.

For raw Codex JSONL sessions that did not pass through `PreCompact`, the
explicit fallback (`simba codex-status --auto-extract` or
`simba codex-extract --run`) stores memories with the same `sessionSource`, so
ordinary recall and RLM pointers can reconnect them to the lossless transcript
when the transcript is available.
`simba codex-extract --run --trace` also writes a replayable analysis artifact
for inspecting which candidate memories were produced and why they persisted.

For exact text recovery, `simba sessions index --latest` builds a rebuildable
SQLite/FTS sidecar over raw transcript messages in `.simba/simba.db`.
`simba sessions search "exact error text"` returns the session id, message
index/span, role, transcript path, and file references. This is intentionally an
operator/RLM navigation index; it does not add raw session text to hook context.

For opt-in agent access, run `simba config set sessions.evidence_enabled true`
from the checkout (use local config). Start the RLM MCP server in that checkout;
it does not accept a caller-selected project. `sessions_search` returns short
snippets from already-indexed messages; `sessions_read` takes a hit's
`message_id` and returns a bounded window. The prompt hook provides guidance
without running a search or injecting transcript text. Continue to use Billion
Context for folds in the current conversation. See
[Evidence on Demand](docs/plans/34-evidence-on-demand.md) for current limits and evals.

**How lossless navigation works:**

1. `rlm_recall("what did we decide about X")` → project-scoped vector recall returns **pointers** `{snippet, transcript_id, similarity, available}`.
2. `rlm_grep(transcript_id, "X")` → matches with line numbers + char offsets.
3. `rlm_peek` / `rlm_window` → read the exact region losslessly; repeat across regions/transcripts as needed.

RLM exposes navigation primitives as MCP tools on the
[Neuron](#neuron--neuro-symbolic-logic-server) server, so the agent already in
the loop can perform the recursion. Simba also has an autonomous engine
(`rlm.engine`) for agentless digest work — see [below](#autonomous-engine).

### RLM MCP Tools

| Tool | Purpose |
|------|---------|
| `rlm_recall` | Find transcripts relevant to a query (project-scoped); returns navigable pointers |
| `rlm_grep` | Regex-search a transcript; returns matches with line numbers + char offsets |
| `rlm_peek` | Return an exact character range of a transcript |
| `rlm_window` | Return transcript text within ±radius chars of an offset (expand a grep hit) |
| `rlm_head` / `rlm_tail` | Return the first / last N lines of a transcript |

Recall is **project-scoped** (it reuses the leak-free LanceDB recall), so a transcript from another repo never surfaces. Configure via `simba config` (`rlm` section): `max_search_matches`, `regex_timeout_seconds`, `lru_documents`, `transcript_source`, `default_max_pointers`.

### Autonomous engine

Two useful knobs:

- **Passive pointers** — `rlm.inject_pointers` makes `UserPromptSubmit` surface navigable transcripts (an `<rlm-pointers>` block) every turn, so the agent knows it can go lossless. It is on by default; set it to `false` to suppress pointer injection.
- **Autonomous engine** — `rlm.engine=claude-cli` lets Simba run the recursion itself in **agentless** contexts. After a session compacts (`PreCompact`), it spawns a **detached, cheap** `claude -p` (default `--model haiku`, never Opus) that navigates the transcript via the `rlm_*` tools and stores memories. Set `rlm.engine=claude` to disable autonomous spend.

```bash
simba config set rlm.inject_pointers false    # disable pointer injection
simba config set rlm.engine claude-cli        # enable autonomous digest (default)
simba config set rlm.engine claude       # disable autonomous digest
simba rlm digest --latest                # manual one-shot on the newest transcript
simba rlm complete <id> --stored N       # the spawned agent calls this to close its job
```

Guardrails: configurable, cheap-by-default, **detached** (never blocks a hook), rate-limited (`engine_min_new_exchanges`), and deduped via the `rlm_jobs` table. Point it at a cheaper backend (DeepSeek/OpenRouter/local) with `engine_base_url` + `engine_api_key_env`, or set `rlm.engine=claude` to disable autonomous digest.

> **Roadmap:** RLM navigation + lossless recall, the autonomous engine **Phase 1 (`claude-cli`)**, **episodic consolidation (L2)**, **hybrid BM25+vector recall (L3)**, and the **temporal entity-relationship knowledge graph (L4)** are implemented. Planned: engine phases **`api`** (OpenAI-compatible / DeepSeek) and **`local-gguf`** (offline).

### Episodic consolidation (L2)

Raw memories are per-fact (≤200 chars). **Episodic consolidation** rolls a whole session's memories into one coarser `EPISODE` memory — a tier between per-fact memories and the L4 knowledge graph. It reuses the **same RLM engine**, so consolidation is engine-gated and agentless: the configured engine spawns a detached agent that reads the session's memories, synthesizes one episode, and stores it with `--type EPISODE`. Because an episode is a normal memory, it is embedded, project-scoped, and surfaced by ordinary (and hybrid) recall.

```bash
simba config set rlm.engine claude-cli              # episodes reuse the RLM engine
simba memory consolidate                            # this project's eligible sessions
simba memory consolidate --session <id>             # one session
simba memory consolidate --all                      # every project's eligible sessions
simba config set episodes.min_memories 5            # min memories before a session is worth an episode
simba config set episodes.auto_on_precompact true   # auto at session end (default)
simba config set episodes.scheduler_enabled true    # also via the sync scheduler (default)
```

A session is *eligible* once it has ≥ `episodes.min_memories` memories and no episode yet — that rule naturally defers a just-ended session until its memories land, so consolidation never races the digest. Dispatch is engine-gated (no engine ⇒ no-op), **detached** (never blocks a hook), and deduped via the `episode_jobs` table; the agent calls `simba episodes complete <id>` to close its job.

## Orchestration — Agent Dispatch Server

Orchestration is an MCP server for async agent dispatch, status tracking, and process management.

### Setup

```bash
# Register the MCP server with Claude Code and bootstrap agent definitions
simba orchestration install

# With hot-reload proxy (useful during development)
simba orchestration install --proxy
```

This registers Orchestration as an MCP server in `.claude/settings.json` and creates agent definition files in `.claude/agents/`.

### MCP Tools

Orchestration exposes 4 tools via the Model Context Protocol:

| Tool | Purpose |
|------|---------|
| `dispatch_agent` | Launch an async subagent (non-blocking) |
| `agent_status_update` | Report subagent progress |
| `agent_status_check` | Check subagent completion status |
| `reload_server` | Hot-reload the MCP backend (proxy mode) |

### Agent Management

```bash
# Update agent status (called by subagents, not users)
simba orchestration status <ticket_id> completed
simba orchestration status <ticket_id> failed -m "error message"
```

### Managed Sections

Orchestration manages auto-updated sections in CLAUDE.md and agent definition files using `<!-- BEGIN SIMBA:name -->` markers. These sections contain tool instructions, workflows, and agent-specific guidance.

```bash
# Update managed sections in CLAUDE.md and agent files
simba orchestration sync

# Inject markers into agent definition files
simba orchestration agents --inject

# Update content in existing markers
simba orchestration agents --update
```

## Large-Transcript Notice

The PreToolUse hook offers a large-transcript notice at a configurable threshold
(`hooks.context_low_bytes`, default 8,000,000 bytes; `0` disables it). It measures
bytes since the last detected compaction or session start using a bounded scan.
If the boundary is unknown because the scan was clipped, it stays quiet. This is
a rough size heuristic; actual context usage is unknown. The notice suggests `/compact` at a
convenient stopping point and requires no immediate action.

Notices are claimed atomically per canonical transcript path and compaction
boundary, so concurrent hooks and interleaved chats cannot repeat the same
notice. A new detected compaction rearms it after enough subsequent growth;
an old marker leaving the scan window does not. Unavailable notice storage
stays quiet. Claude shows a short human-facing notice; clients that support
PreToolUse context injection also receive `<context-low-warning>`.

Compaction continues to use the existing PreCompact export and extraction flow.

## Sync Pipeline

Automatic indexing and learning extraction from project files and session transcripts.

```bash
simba sync run                              # Full cycle: index + extract
simba sync schedule --interval 300          # Run every 5 minutes
simba server --sync-interval 300            # Start daemon with periodic sync
```

The sync pipeline:
1. **Index** — scans project files and builds the search database
2. **Extract** — processes exported transcripts and stores learnings in semantic memory

Sync can also be triggered via `POST /sync` on the daemon, which the SessionStart hook does automatically.

## Tool-call redirect

Steer bare commands to better tooling — e.g. `cargo …` → `soldr cargo …`, `python …` → `uv run python …`. A PreToolUse check parses each Bash command (handling `env VAR=…` prefixes, `&&`/`;`/`|` segments, nested `bash -c "…"`, and `uv run <tool>`) and matches it against your redirect rules. Two rule kinds:
- **Program rules** — swap the leading token (`cargo` → `soldr cargo`).
- **Pattern rules** — a regex over the whole command + `re.sub` rewrite, for **flag-level fixes** (e.g. `rg -rln` → `rg -ln`). Checked before program rules.

**Built-in (no config):** the universal grep→rg `-r` trap. In ripgrep `-r` is `--replace` (it eats the next token) and recursion + line numbers are default, so a grep-style bundle like `rg -rn` / `-rl` / `-rln` / `-nr` silently becomes `--replace` and corrupts output. simba ships a default pattern rule that drops the bundled `-r` (`rg -rn` → `rg -n`) and **auto-rewrites** — a real `--replace` (`rg -r new`, `rg -rnew old`, `rg --replace`) is left untouched. Disable everything with `hooks.redirect_enabled=false`.

Two modes (`hooks.redirect_mode`; a rule may override its own via `mode = "rewrite"`):
- **`deny`** (default) — blocks the call with a `permissionDecision: deny` whose reason names the corrected command; the model re-issues it. Works in every case.
- **`rewrite`** — silently substitutes the command via PreToolUse `updatedInput` (no model retry) for simple leading-program commands (`cargo build` → `soldr cargo build`); anything fancier (env-prefixed, multi-segment, `uv run`, nested shell) safely falls back to `deny` so a broken command is never synthesized. **Opt-in and not yet verified live — sanity-check that silent rewrites actually take effect in your setup (esp. under `--dangerously-skip-permissions`) before relying on it; `deny` is the reliable default.**

Rules come from **both** a version-controlled `.simba/redirects.toml` and a CLI-managed store, merged and project-scoped:

```bash
simba rule redirect add cargo "soldr cargo" --reason "use the pinned toolchain"
simba rule redirect add python "uv run python"
simba rule redirect list
simba rule redirect rm cargo
simba config set hooks.redirect_mode rewrite   # opt into silent rewrite
```

```toml
# .simba/redirects.toml
[[redirect]]                       # program rule
program = "cargo"
replacement = "soldr cargo"
reason = "use the pinned rustup toolchain"

[[redirect]]                       # pattern rule (flag-level fix), e.g. always-on silent fix
pattern = '\bblack\b'
rewrite = 'ruff format'
mode = "rewrite"                   # per-rule override of hooks.redirect_mode
reason = "black -> ruff format"
```

> **Activate it:** beyond the **built-in** rg `-r` fix above, project rules are empty by default — add your own per-repo (the CLI or `.simba/redirects.toml`). Project rules win on first-match; built-ins fill the rest. It's the deterministic sibling of the semantic [tool-rule deny](#guardian--claudemd-rule-enforcement) (which blocks by similarity to learned errors).

## Guardian — CLAUDE.md Rule Enforcement

Extracts content between `<!-- BEGIN SIMBA:core -->` tags from the intended project rule surfaces — top-level CLAUDE.md / AGENTS.md and `.claude/rules/{guardian.core_filename}` — and injects it as context on every prompt. On session stop, checks whether Claude's response contains the `[✓ rules]` compliance signal.

Mark critical rules in your CLAUDE.md:

```markdown
## Critical Constraints
<!-- BEGIN SIMBA:core -->
- Never delete files without confirmation
- Always run tests before committing
<!-- END SIMBA:core -->
```

These rules are reinforced on every prompt regardless of context window state.

For lower token tax, use the deterministic capsule compiler:

```bash
simba config set guardian.core_injection_mode capsule
simba config set hooks.guardian_signal_gated true
```

The full CORE file remains the source of truth; capsule mode injects a short
reminder with a source pointer, and the guardian signal gate controls whether
that reminder needs to be re-injected on a given turn.

## Markers CLI

Discover, audit, update, and migrate SIMBA markers across `.md` files.

```bash
simba markers list                    # Scan for all markers, show file/section/line
simba markers audit                   # Find unused, orphaned, or stale sections
simba markers update                  # Bulk-update all markers with current templates
simba markers show completion_protocol # Print a section's template content
simba markers migrate --path /project # Convert NEURON:*, CORE, etc. to SIMBA format
simba markers migrate --dry-run       # Preview without modifying files
```

The `migrate` command converts non-SIMBA markers (`<!-- BEGIN NEURON:name -->`, `<!-- CORE -->`, bare `<!-- BEGIN X -->`) to proper `<!-- BEGIN SIMBA:name -->` format, preserving body content.

## Skills

Skills are slash-command invocable capabilities defined in `skills/`. They run as forked agents with restricted tool access.

### `/simba-onboard` — Project Onboarding

Interactive skill that analyzes your project's markdown files and generates consolidated core instructions with SIMBA markers:

1. Reads CLAUDE.md, AGENTS.md, and all `.claude/**/*.md` files
2. Extracts key instructions into categories (constraints, build commands, environment, code style, workflow, agent rules)
3. Generates `.claude/rules/CORE_INSTRUCTIONS.md` with SIMBA marker sections
4. Presents content for user verification before writing
5. Wires references into CLAUDE.md and AGENTS.md

```bash
# In Claude Code, after simba install:
/simba-onboard
```

The skill is automatically installed by `simba install`. It creates a structure similar to:

```markdown
# .claude/rules/CORE_INSTRUCTIONS.md
<!-- BEGIN SIMBA:constraints -->
## Critical Constraints
- Never delete files without confirmation
<!-- END SIMBA:constraints -->

<!-- BEGIN SIMBA:build_commands -->
## Build & Test
make && make test
<!-- END SIMBA:build_commands -->
```

### Chat-session analysis

Simba analyzes chat sessions through runtime-specific capture paths and a shared
memory store:

1. **Claude Code, Codex, and pi PreCompact** export the session transcript to
   `~/.claude/transcripts/{sessionId}/` with `status: "pending_extraction"`.
   The pi bridge forwards `session_before_compact` / `session_compact` into the
   same canonical PreCompact behavior.
2. **Next-session extraction** detects pending exports on
   `SessionStart` and injects extraction instructions. `/memories-learn` remains
   the explicit manual path for reading a pending transcript and storing
   learnings.
3. **Codex raw-JSONL fallback** covers sessions where `PreCompact` did not run
   or has not been trusted yet. `simba codex-status --auto-extract` reads the
   newest `${CODEX_HOME:-$HOME/.codex}/sessions/**/*.jsonl` transcript, runs
   conservative heuristic extraction, stores learnings through `/store`, and
   appends a done record to
   `${CODEX_HOME:-$HOME/.codex}/simba/extractions.jsonl` only after successful
   storage. `simba codex-extract` still prints the manual prompt, and
   `simba codex-extract --run` runs the same storage path explicitly. Add
   `--trace` to write a JSONL analysis run with candidate evidence, source
   spans, keep decisions, store outcomes, negative lessons for failed
   candidates, and final status.
4. **RLM lossless recall and digest** keep the full transcript navigable by
   `sessionSource`; the autonomous engine can digest full transcripts in the
   background while the MCP tools let the active agent inspect exact transcript
   slices.
5. **Raw message sidecar indexing** is available on demand:
   `simba sessions index --latest` or `simba sessions index --path <file>`
   populates `.simba/simba.db`, and `simba sessions search "exact error text"`
   recovers the source session/message/file references without adding raw
   transcript text to ordinary hook context.
6. **Active task snapshots** preserve compact current-work state separately
   from semantic memory. `simba task snapshot save --task "..." --next-step "..."`
   appends task, summary, branch/worktree, files, blockers, and next step;
   `show` reads the latest active row and `clear` appends a cleared row. The
   UserPromptSubmit hook can inject the latest same-project snapshot as one tiny
   `<active-task-snapshot>` block.
7. **Episodic consolidation** rolls a session's stored memories into a coarser
   `EPISODE` memory once enough facts exist, so the next recall can retrieve
   both specific memories and a session-level summary.

New writes also append sidecar metadata in `.simba/simba.db`: raw message
indexes, task snapshots, supersession lineage, judge-log decisions, precomputed
conflicts, provenance/temporal fields, trust source/origin, and quality counters.
Superseded LanceDB rows are retained and demoted at recall with `supersededBy`;
pending lower-trust replacements are shown as diagnostics until
`simba memory supersession confirm|reject <audit_id>` records an append-only
decision. Structured recall filters can be typed inline: `type:`, `project:`,
`after:`, `before:`, `tag:`, `path:`, and `symbol:`.

Memory types: `GOTCHA`, `WORKING_SOLUTION`, `PATTERN`, `DECISION`, `FAILURE`, `PREFERENCE`

Extraction follows quality rules baked into the prompt (shared by the hook and
the skill): keep content within the configured cap, preserve proper nouns / file
paths / identifiers verbatim, preserve numeric precision (never weaken an exact
value), and resolve relative dates to absolute ones.

The content cap is configurable via `memory.max_content_length` (defaults to
200) — set it with `simba config set memory.max_content_length <N>` (globally),
or per-project in `.simba/config.toml`. It is the single source of truth: the
same value enforced on storage is the number every extraction / digest / episode
/ reflection prompt tells the agent to stay under. Note the trade-off — content
(not the unbounded `context` field) is what recall injects into the agent, so a
larger cap means more tokens per memory and, under the recall token budget, can
surface **fewer** memories per turn. Raise it for richer facts; keep it tight to
fit more memories.

Transcript extraction can also be invoked manually with `/memories-learn`.

### `/memories-sanitize` — Review and Clean Up Memories

Manual skill for auditing the memory database:
1. Lists all memories via `GET /list`
2. Identifies invalid, outdated, superseded, or misleading entries
3. Deletes bad memories via `DELETE /memory/{id}`
4. Optionally stores corrected replacements

Use when memory quality degrades or after bulk extraction sessions.

### `/memories-recall-verify` — Self-Correcting Recall

Use before answering a memory-dependent question when the recalled memories look
**ambiguous, conflicting, scope-mismatched, or insufficient**. Instead of
answering from the first plausible hit, the skill drives a correction loop:

1. Recall via `simba memory recall "<question>"`.
2. Detect the failure mode (multiple instances of a generic referent, conflicting
   values, wrong-entity match, or nothing relevant).
3. **Re-query** with a narrower entity/attribute; broaden only if empty.
4. Resolve conflicts by recency (`recency="newest"` / KG `valid_to`).
5. Answer with a clear winner, **ask** to disambiguate when still unclear, or say
   "not in memory" — never fabricate.

### Memory Pipeline Flow

```
Claude/Codex/pi session compacts
    → PreCompact exports ~/.claude/transcripts/{sessionId}/metadata.json
    → Next SessionStart or /memories-learn extracts and POSTs to /store

Codex raw-JSONL fallback, when needed
    → simba codex-status sees newest ~/.codex/sessions/**/*.jsonl
    → --auto-extract stores learnings and appends ~/.codex/simba/extractions.jsonl

Stored learnings
    → semantic memories in LanceDB with sessionSource + projectPath
    → simba sync extract converts memories to proven facts (SQLite)
    → RLM pointers reconnect memories to lossless transcripts when available
    → episodic consolidation stores EPISODE summaries for eligible sessions
    → UserPromptSubmit + PreToolUse hooks recall memories on future prompts
```

## Project Search

Per-project session memory and semantic search. Combines SQLite FTS5 with QMD semantic search.

```bash
simba search init                    # Initialize project memory
simba search add-session "summary" '["files"]' '["tools"]' "tags"
simba search add-knowledge "area" "description" "details"
simba search add-fact "fact text" "category"
simba search search "query"          # Search project memory
simba search context "query"         # Get combined RAG context
simba search recent 5                # View recent sessions
simba search stats                   # Show statistics
```

Optional external tools for enhanced search:
- [ripgrep](https://github.com/BurntSushi/ripgrep) — fast file discovery
- [fzf](https://github.com/junegunn/fzf) — fuzzy filtering for file suggestions
- [qmd](https://github.com/tobi/qmd) — semantic markdown search
  (`simba update-qmd` installs or upgrades it: `bun install -g @tobilu/qmd@latest`,
  npm when bun is missing; a major-version upgrade first backs up qmd's index,
  which the new version migrates on open; `--dry-run` shows what it would do)

**qmd context is scoped to the current project.** On each prompt, simba
searches only the qmd collection whose directory contains the working
directory (the innermost one wins) and passes it as `qmd search -c`. qmd's
index is global, so an unscoped search would return other repositories'
documents. A directory with no collection gets no code context.

**Missing collections are created lazily.** When a prompt in a git project finds
no collection, simba runs `qmd collection add <git root> --name <dir name>
--mask '**/*.md'` once in a detached, low-priority process (log:
`~/.cache/simba/qmd-autoindex/<name>.log`). It never indexes a non-git
directory, the home directory or its ancestors, or anything on a network
filesystem (SMB, NFS, AFP, ...; an unreadable mount table counts as network).
Each root is tried at most once a day. Only keyword (BM25) indexing runs; run
`qmd embed` yourself for vectors. Turn it off with
`simba config set search.qmd_auto_index false`.

## CLI Reference

```
simba install                 Register hooks + skills (project-local)
simba install --global        Register hooks + skills (~/.claude/)
simba install --remove        Remove hooks and skills
simba codex-install           Install user-level Codex hooks, skills, and RLM
simba codex-install --remove  Remove Simba's user-level Codex integration
simba codex-status            Check daemon health + extraction status
simba codex-status --auto-extract
                              Explicit raw-JSONL fallback extraction
simba codex-extract           Print manual extraction prompt for latest transcript
simba codex-extract --run     Run conservative heuristic extraction now
simba codex-extract --run --trace
                              Write an analysis trace while extracting
simba codex-curate --latest   Write a review report for the newest trace
simba codex-curate --trace PATH [--json]
                              Write markdown/JSON trace curator report
simba codex-curate review REPORT --accept N
                              Append labels and print manual store commands
simba codex-recall <query>    Query semantic memory via /recall
simba codex-finalize          Run end-of-task signal/error checks
simba codex-automation        Print a suggested Codex automation directive
simba sessions index --latest Index newest raw transcript messages
simba sessions search <query> Search raw message sidecar
simba task snapshot save      Save compact current-work state
simba task snapshot show      Show latest active task snapshot
simba task snapshot clear     Clear active task snapshot append-only
simba pi-install              Install the pi bridge extension (~/.pi/agent)
simba pi-install --remove     Remove the pi bridge extension
simba server [opts]           Start memory daemon
simba neuron run              Run neuron MCP server (truth/verify)
simba orchestration install   Register orchestration MCP server
simba orchestration run       Run orchestration MCP server
simba orchestration proxy     Run via hot-reload proxy
simba orchestration sync      Update managed sections
simba orchestration agents    Manage agent definition files
simba orchestration status    Update agent task status
simba config list              List all configurable sections
simba config get <key>         Print effective value (e.g. memory.port)
simba config set <key> <val>   Set a config value (local)
simba config set --global ...  Set a config value (global)
simba config reset <key>       Remove a local override
simba config show              Dump full effective config
simba config edit [--global]   Open config.toml in $EDITOR
simba markers list             List all SIMBA markers in .md files
simba markers audit            Compare markers vs MANAGED_SECTIONS
simba markers update           Update markers with current templates
simba markers show <section>   Print raw template for a section
simba markers migrate          Convert non-SIMBA markers to SIMBA format
simba search <cmd>            Project memory operations
simba sync run           Run a full sync cycle (index + extract)
simba sync index         Index project files only
simba sync extract       Extract learnings from transcripts only
simba sync status        Show sync pipeline status
simba sync schedule      Run sync on a periodic interval
simba stats              Token economics and project statistics
simba hook <event>       Run a hook (called by Claude Code / Codex, not users)
simba hook-canonical <event>
                         Run a canonical hook, print CanonicalResult JSON (used by pi)
```

## Development

```bash
git clone git@github.com:mahmoudimus/simba.git
cd simba
uv sync

# Run tests
uv run pytest                     # all tests (~625)
uv run pytest -x                  # stop on first failure
uv run pytest -k "test_name"      # specific test

# Lint and format
uv run ruff check src/ tests/
uv run ruff format src/ tests/
uv run ruff check --fix src/

# Type check
uv run pyrefly check
```

### Code Style

- Module-level imports only: `import X` then `X.Y`, not `from X import Y`
- Exemptions: `from __future__ import annotations`, `from typing import TYPE_CHECKING`
- `pathlib.Path` over `os.path`

### Pre-commit Hooks

```bash
uv run pre-commit install
```

## Data Storage

All project-level data lives under a single `.simba/` directory in the project root:

```
.simba/
  simba.db             SQLite — knowledge graph (kg_edges + FTS5), activities, reflections, agent runs, sessions/knowledge/facts, sync watermarks
  memory/              LanceDB vector database (semantic memories) + memory_fts.db keyword mirror
  search/              Search activity log
  tailor/              Error reflection journal (JSONL)
  config.toml          Local configuration overrides (optional)
```

This directory is gitignored. The embedding model cache lives in `~/.cache/huggingface/hub/`.

All SQLite access goes through a **vendored [peewee](https://github.com/coleifer/peewee) ORM** (`src/simba/_vendor/`, kept in-tree to preserve the zero-dependency install). Tables are peewee models; the FTS5 virtual tables + sync triggers and a few introspection/migration paths stay as raw SQL by necessity. LanceDB remains the source of truth for vectors; the `memory_fts.db` keyword mirror is rebuildable.

## Unified Configuration

All simba settings are configurable via TOML files with git-style scoping:

```
~/.config/simba/config.toml     # --global (user-wide defaults)
.simba/config.toml              # local (project-specific overrides)
```

Precedence: **local > global > code defaults**. CLI arguments still override config file values.

```bash
simba config list                              # Show all sections + fields
simba config get memory.port                   # Print effective value
simba config set memory.min_similarity 0.40    # Write to local config
simba config set --global memory.port 9000     # Write to global config
simba config reset memory.min_similarity       # Revert to default
simba config show                              # Dump full effective config
```

### Configurable Sections

| Section | Config Class | Key Fields |
|---------|-------------|------------|
| `memory` | `MemoryConfig` | port, min_similarity, max_results, sync_interval, ... |
| `hooks` | `HooksConfig` | health_timeout, daemon_port, context_low_bytes, task_snapshot_injection_enabled, ... |
| `sync` | `SyncConfig` | daemon_url, batch_limit, retry_count, default_interval, ... |
| `search` | `SearchConfig` | max_context_tokens, min_query_length, memory_token_budget, ... |
| `sessions` | `SessionsConfig` | search_limit |

New config sections can be added by decorating a dataclass with `@simba.config.configurable("section_name")`.

## Configuration Reference

### Memory Daemon

| Field | Default | Description |
|-------|---------|-------------|
| `port` | 8741 | Daemon listen port |
| `db_path` | `""` (`.simba/memory` in the primary checkout or cwd) | Database directory |
| `embedding_dims` | 2048 | Embedding vector dimensions |
| `embedding_model` | nemotron-3-embed-1b | Default embedder (2026-11-23 `simba eval embedders` beat bge-large on LoCoMo + LongMemEval-S) |
| `model_repo` | mradermacher/Nemotron-3-Embed-1B-BF16-GGUF | HuggingFace repo |
| `model_file` | Nemotron-3-Embed-1B-BF16.Q8_0.gguf | GGUF file name |
| `embed_n_ctx` | 4096 | In-process context = max tokens per text (capped at the model's training context; 0 = training context) |
| `embed_doc_prefix` / `embed_query_prefix` | `"passage: "` / `"query: "` | Per-model task prefixes |
| `model_path` | `""` (auto-download) | Local path to GGUF file |
| `n_gpu_layers` | -1 | GPU layers (-1=all, 0=CPU only) |
| `embed_url` | `""` (in-process) | External embedding server URL |
| `min_similarity` | 0.35 | Minimum cosine similarity for recall (precise queries) |
| `max_results` | 3 | Maximum memories returned per query (precise queries) |
| `anticipated_query_max_per_memory` | 5 | Max future query phrasings stored per memory in the append-only anticipated-query sidecar |
| `anticipated_query_recall_enabled` | false | Fold matching anticipated-query sidecar rows into hybrid recall |
| `anticipated_query_weight` | 1.0 | RRF weight for the anticipated-query recall arm |
| `anticipated_query_candidate_pool` | 20 | Max anticipated-query matches considered per recall |
| `duplicate_threshold` | 0.92 | Similarity threshold for dedup |
| `supersede_enabled` | true | Append supersession lineage for near-duplicate same-type memories and demote older rows on recall |
| `supersede_threshold` | 0.85 | Supersede band floor (below `duplicate_threshold`) |
| `supersede_trust_gate_enabled` | true | Require confirmation when a lower-trust near-duplicate would replace a stronger memory |
| `supersede_trust_margin` | 0.05 | Minimum trust-score gap before supersession becomes `pending_confirmation` |
| `max_content_length` | 200 | Max memory content length (chars). Single source of truth — enforced on storage **and** the cap every extraction/digest/episode/reflection prompt cites. Larger = richer facts but more tokens per memory (can surface fewer per turn under the recall budget). |
| `sync_interval` | 0 | Sync interval in seconds (0=disabled) |
| `outcome_quality_weight` | 0.0 | Default-off strength/decay contribution from `use_count` vs `noise_count` quality counters |
| `diagnostics_after` | 50 | Emit diagnostics report every N requests |
| `shutdown_timeout` | 10.0 | Graceful shutdown budget in seconds — governs both uvicorn's `timeout_graceful_shutdown` and the fire-and-forget background-task drain budget (one knob, both uses) |
| `hybrid_enabled` | true | Fuse BM25 keyword arm with the vector arm (RRF) |
| `rrf_k` | 20 | Reciprocal Rank Fusion rank constant (swept 2026-06-06: 20 beat 60 on LoCoMo) |
| `fts_candidate_pool` | 20 | Candidates pulled per arm before fusion |
| `fts_tokenize` | trigram | FTS5 tokenizer (trigram \| porter \| unicode61) |
| `vector_weight` | 1.0 | RRF weight for the vector arm |
| `keyword_weight` | 1.0 | RRF weight for the keyword arm |
| `intent_aware` | true | Adapt recall breadth to query intent (broad vs precise) |
| `min_similarity_broad` | 0.28 | Cosine floor for broad/aggregation queries |
| `max_results_broad` | 8 | Maximum memories returned for broad queries |
| `fts_candidate_pool_broad` | 40 | Candidate pool for broad queries |
| `fts_max_terms` | 12 | Cap on high-signal terms fed to the keyword arm |
| `expansion_enabled` | true | 2nd HyDE vector arm over the focused-term string |

### Neuron

| Field | Default | Description |
|-------|---------|-------------|
| `db_path` | `.simba/simba.db` | Truth DB + temporal knowledge graph (`kg_edges`) |

### Orchestration

| Field | Default | Description |
|-------|---------|-------------|
| `agents_dir` | `.claude/agents` | Agent definition files (Claude Code convention) |
| `db_path` | `.simba/simba.db` | Agent runs and logs (agent_runs, agent_logs tables) |

## License

[MIT](LICENSE)
