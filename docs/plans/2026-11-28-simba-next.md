# Simba next: docs, thresholds, query-clean A/B, tool-failure hook, MCP install, recall memory

**Goal:** six follow-ups after the Nemotron switch (user request 2026-11-28).
**Architecture:** independent changes in `src/simba/`; two measurement tasks write reports that a final task turns into defaults.
**Tech stack:** Python 3.13, uv, pytest, ruff; llama-cpp-python 0.3.38; LanceDB 0.27.
**Spec:** none (requirements below and in the coordinator's chat summary).
**Detail:** contracts
**Full suite:** yes
**Target-min:** 14
**Ignore:** _gitless/, .simba/, graphify-out/

## Global constraints

- Every config value is a field on a `@configurable` dataclass, settable via `simba config`. New levers default OFF unless a task measures parity (then cite the numbers in the config comment).
- Append-only storage. Hooks read transcripts only through `hooks/_tail.py` bounded readers.
- **All tests and measurements run on Pascal, never on this Mac** (the Mac is loaded). Use `PR=/private/tmp/claude-501/-Volumes-code-src-ai-simba/270440ee-aa15-4204-9cff-1fcb23d339ee/scratchpad/pascal_run.sh`; run `$PR <task-id-lowercase> /Volumes/code/src/ai/simba-next .venv/bin/python -m pytest -p no:cacheprovider <tests>`. It rsyncs the tree and isolates HOME/TMPDIR/uv on Pascal's external volume. On Pascal `$DATA` holds `model/Nemotron-3-Embed-1B-BF16.Q8_0.gguf`, `datasets/locomo/locomo10.json`, `datasets/longmemeval/longmemeval_s_cleaned.json`, `memory/memories.lance` (LanceDB dir, table `memories`, 23,064 rows, 2048-d, unit vectors) and `samples.json`. Never write outside `/Volumes/nanocode/aiwork/simba` on Pascal.
- Lint before reporting: `uv run ruff check <files> && uv run ruff format --check <files>` (local, cheap).
- Reports go to `_gitless/2026-11-28-<topic>.md` (untracked); every number in them is computed by the task's script, never typed by hand.
- Do not edit `/Volumes/code/src/ai/simba` (main checkout has the user's uncommitted edits).
- Nemotron recipe: doc prefix `"passage: "`, query prefix `"query: "`, mean pooling, unit-normalized, `embed_n_ctx` 4096.

## Main diagram

```mermaid
flowchart LR
  T1["T1 docs: embedder facts"]
  T2["T2 threshold calibration report"]
  T3["T3 query-clean quality report"]
  T4["T4 PostToolUseFailure hook"]
  T5["T5 MCP registration module"]
  T6["T6 resident vector search"]
  T7["T7 apply measured defaults"]
  T8["T8 wire MCP install into CLI"]
  %% taskgraph
  T1 --> T7
  T2 --> T7
  T3 --> T7
  T6 --> T7
  T4 --> T8
  T5 --> T8
```

## File structure

- `.claude/rules/CORE_INSTRUCTIONS.md`, `CLAUDE.md`: embedder facts (T1), thresholds line (T7).
- `scripts/calibrate_thresholds.py`: T2 measurement. `scripts/judge_recall_query_clean.py`: T3.
- `src/simba/hooks/post_tool_use.py`, `.claude-plugin/hooks.json`, `src/simba/__main__.py`: T4.
- `src/simba/mcp_install.py`: T5. `src/simba/memory/vector_db.py`, `src/simba/memory/vector_cache.py`: T6.

## Section A: docs

### T1 embedder facts in re-injected rules · Complexity 1 · Est. context 22k
**Owns:** .claude/rules/CORE_INSTRUCTIONS.md, CLAUDE.md
**Components:** 1
**LOC owned:** 8
**Tests:** fast
**Kind:** mechanical
**Model:** haiku
**Est. time:** 1.5 min
**Consumes:** none
**Produces:** none
**Review Focus:** `markers_audit_clean`: `uv run simba markers audit` reports no broken SIMBA markers.
**Test code:** named: `grep -c nomic` on both files returns 0; `grep -c "passage: "` on CORE_INSTRUCTIONS.md returns >= 1.
**Steps:** replace nomic-embed-text / Q4_K_M / ~81MB / `search_document`/`search_query` with Nemotron-3-Embed-1B Q8_0 GGUF (2048-d, ~1.1 GB, auto-downloaded), prefixes `passage: ` (store) / `query: ` (recall). Keep every `SIMBA:` marker line byte-identical.

## Section B: measurement (app type: data pipeline; categories numeric, state)
**Probe entry:** run=python scripts/calibrate_thresholds.py --help

### T2 threshold calibration under Nemotron · Complexity 5 · Est. context 60k
**Owns:** scripts/calibrate_thresholds.py, _gitless/2026-11-28-threshold-calibration.md
**Components:** 2
**LOC owned:** 220
**Tests:** slow
**Model:** sonnet
**Est. time:** 5 min
**Consumes:** none
**Produces:** report with a `## Recommended defaults` table: `field | current | recommended | evidence`, for `memory.min_similarity` (0.35), `memory.min_similarity_broad` (0.28), `hooks.prompt_min_similarity` (0.45), `memory.duplicate_threshold` (0.92), `memory.supersede_threshold` (0.85).
**Review Focus:** `same_operating_point`: for each floor report gold-recall and mean injected count at the current value and at the recommendation, on LoCoMo (full) and LongMemEval-S (150-question stratified sample, seed 20261123); `dup_quantile`: duplicate/supersede thresholds mapped by matching the nearest-neighbour similarity quantile of the live corpus under BGE (backup table `memories_backup_*` is NOT on Pascal: compute BGE NN quantiles locally read-only from `/Users/mahmoud/src/ai/simba/.simba/memory/memories.lance`, table `memories_backup_20261124T193411Z`, vectors unnormalized so normalize first) and under Nemotron (`$DATA/memory`).
**Test code:** named: script `--selftest` asserts quantile mapping of a toy pair (BGE sims [0.9,0.95], Nemotron [0.7,0.8], q of 0.92 -> 0.74 by linear interpolation).
**Notes:** reuse `simba.eval.recall_adapter.build_retriever` and `simba.eval.runner.run_eval` (see `src/simba/eval/embedders/arms.py:run_pipeline`) with the effective memory config, reranker off; vary only the floor under test. Embed on Pascal with the Nemotron recipe. A recommendation keeps the current value unless the data shows a clear shift; say so explicitly.

### T3 recall-query-clean quality A/B · Complexity 4 · Est. context 50k
**Owns:** scripts/judge_recall_query_clean.py, _gitless/2026-11-28-recall-query-clean-ab.md
**Notes:** the cleaner under test is `simba.hooks.recall_query.clean` (already on main).
**Components:** 2
**LOC owned:** 180
**Tests:** slow
**Model:** sonnet
**Est. time:** 4 min
**Consumes:** none
**Produces:** report ending `Verdict: enable | keep-off` with counts.
**Review Focus:** `blinded`: for each of the 160 texts in `$DATA/samples.json` the script emits two top-5 lists labelled A/B in a seeded random order (seed 7), vector search over `$DATA/memory`; the judge (you) marks for every listed memory whether it is relevant to the CLEANED text, without knowing A/B identity; the script unblinds and reports relevant-per-query for raw vs clean with a paired bootstrap 95% CI (2,000 resamples, seed 7). Skipped (empty after clean) items are counted separately.
**Test code:** named: `--selftest` unblinds a 2-item toy file correctly (A=raw for item 0, A=clean for item 1).

## Section C: hooks and install (app type: CLI; categories protocol, state, file)
**Probe entry:** run=python -m simba hook PostToolUseFailure

### T4 PostToolUseFailure → failure learning · Complexity 4 · Est. context 55k
**Owns:** .claude-plugin/hooks.json, src/simba/hooks/post_tool_use.py, src/simba/__main__.py, tests/hooks/test_post_tool_use_failure.py, tests/test_internal_list_projection_lint.py
**Components:** 2
**LOC owned:** 140
**Tests:** fast
**Model:** sonnet
**Est. time:** 3.5 min
**Consumes:** none
**Produces:** `simba.hooks.post_tool_use.failure_to_response(payload: dict) -> dict | None`
e.g. `failure_to_response({"tool_name":"Bash","error":"Exit code 1\nls: /x: No such file or directory","is_interrupt":False}) -> {"stdout":"","stderr":"ls: /x: No such file or directory","exit_code":1}`
e.g. `failure_to_response({"tool_name":"Bash","error":"Exit code 2\n","is_interrupt":False}) -> {"stdout":"","stderr":"","exit_code":2}`
e.g. `failure_to_response({"tool_name":"Bash","error":"x","is_interrupt":True}) -> None`
**Review Focus:** `interrupt_ignored` (is_interrupt true → no learning); `non_bash_ignored`; `same_path_as_post_tool_use`: a converted payload reaches the existing `_detect_failure` + auto-learn path unchanged; `hooks_json_valid`: JSON parses and lists `PostToolUseFailure` with command `simba hook PostToolUseFailure`.
**Notes:** Real payload (captured 2026-11-28, Claude Code headless): keys `cwd, duration_ms, effort, error, hook_event_name, is_interrupt, permission_mode, prompt_id, session_id, tool_input, tool_name, tool_use_id, transcript_path`; no `tool_response`. Codex is out of scope. If `__main__.py` line numbers move, update the ALLOWLIST lines in `tests/test_internal_list_projection_lint.py`.

### T5 MCP registration module · Complexity 4 · Est. context 45k
**Owns:** src/simba/mcp_install.py, tests/test_mcp_install.py
**Components:** 1
**LOC owned:** 160
**Tests:** fast
**Model:** sonnet
**Est. time:** 3 min
**Consumes:** none
**Produces:** `simba.mcp_install.register(runtime: str, *, remove: bool = False, runner=subprocess.run) -> str`
e.g. `register("claude")` with no existing server runs `claude mcp add --scope user simba-rlm -- <simba> neuron run --root-dir . --rlm-only` → `"added"`
e.g. `register("codex")` when `codex mcp get simba-rlm` shows the same command → `"unchanged"`
e.g. `register("claude")` when the CLI is missing → `"skipped: claude not found"`
**Review Focus:** `preserves_user_entry`: an existing `simba-rlm` with a different command is left alone → `"preserved"`; `remove_only_ours`; `no_shell`: commands are argv lists, never a shell string.
**Notes:** server name `simba-rlm` everywhere (pi already uses it). `<simba>` = `shutil.which("simba") or sys.argv[0]`. Verify on Pascal that Claude Code starts user-scope stdio servers with cwd = project root (state the result in your report); if not, keep `--root-dir .` anyway (it only selects project config) and say so.

### T8 wire MCP registration into install commands · Complexity 2 · Est. context 30k
**Owns:** src/simba/__main__.py, tests/test_install_mcp_wiring.py, tests/test_internal_list_projection_lint.py, README.md
**Components:** 1
**LOC owned:** 40
**Tests:** fast
**Kind:** mechanical
**Model:** haiku
**Est. time:** 1.5 min
**Consumes:** `simba.mcp_install.register(runtime: str, *, remove: bool = False, runner=subprocess.run) -> str` (T5)
**Produces:** none
**Review Focus:** `install_calls_register`: `_cmd_install([])` calls `register("claude")`; `_cmd_codex_install([])` calls `register("codex")`; `--remove` passes `remove=True` (monkeypatched `register`).
**Steps:** add the calls, print the returned status, update README install section and ALLOWLIST lines if moved.

## Section D: recall memory (app type: library; categories numeric, state, concurrency)
**Probe entry:** call=simba.memory.vector_db.search_memories

### T6 resident exact vector search · Complexity 6 · Est. context 70k
**Owns:** src/simba/memory/vector_cache.py, src/simba/memory/vector_db.py, src/simba/memory/config.py, tests/memory/test_vector_cache.py, scripts/bench_vector_search.py
**Components:** 2
**LOC owned:** 260
**Tests:** fast
**Model:** sonnet
**Est. time:** 5.5 min
**Consumes:** none
**Produces:** `simba.memory.vector_cache.VectorCache.top_k(query: numpy.ndarray, k: int) -> list[tuple[str, float]]`
e.g. three unit rows a=[1,0], b=[0.6,0.8], c=[0,1]; `top_k([1,0], 2) -> [("a",1.0),("b",0.6)]`
**Review Focus:** `same_results`: on `$DATA/memory` with 200 queries (first 200 memory contents re-embedded as queries), cached search returns the same ids in the same order as the LanceDB flat search (ties by id); `stale_after_write`: after `table.add` the next search sees the new row (cache keyed by table version, refreshed on change); `rss_and_latency`: bench reports per-query p50/p95 latency and peak RSS for both paths.
**Notes:** lever `memory.vector_cache_enabled: bool = False` in `memory/config.py`; T7 decides the default from your numbers. Cache holds only ids + float32 matrix; content is fetched from LanceDB for the top rows only. `find_duplicates` and `search_memories` both use it when on. Do not touch threshold fields in config.py.

## Section E: defaults

### T7 apply measured defaults · Complexity 3 · Est. context 40k
**Owns:** src/simba/memory/config.py, src/simba/hooks/config.py, .claude/rules/CORE_INSTRUCTIONS.md, CLAUDE.md, tests/memory/test_config.py, tests/hooks/test_config_defaults.py
**Components:** 1
**LOC owned:** 50
**Tests:** fast
**Model:** sonnet
**Est. time:** 2 min
**Consumes:** T2, T3 and T6 reports
**Produces:** none
**Review Focus:** `defaults_match_reports`: each changed default cites its report numbers in the config comment; unchanged ones are left byte-identical.

## Review Focus summary

- B: numeric (quantile mapping, CI), state (seeded sampling). C: protocol (hook payload, CLI argv), state (idempotent registration), file (hooks.json). D: numeric (ties, float32), state (cache staleness), concurrency (refresh under concurrent search).

## Self-review

Coverage: user items 1→T1, 2→T2+T7, 3→T3+T7, 4→T4, 5→T5+T8, 6→T6+T7. No placeholders. T4/T8 share `__main__.py` and the allowlist test, ordered by T4 → T8. T1/T6/T7 share files, ordered by edges into T7.
