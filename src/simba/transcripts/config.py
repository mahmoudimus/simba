"""Configuration for transcript extraction (``simba transcript extract``)."""

from __future__ import annotations

import dataclasses

import simba.config


@simba.config.configurable("transcripts")
@dataclasses.dataclass
class TranscriptsConfig:
    # Extract every new export in the background, one worker at a time. See
    # transcripts/llm_extract.py and
    # docs/adr/2026-11-23-headless-transcript-extraction.md.
    auto_extract: bool = True
    # Each host's transcripts go to that host's own CLI and provider.
    model_pi: str = "deepseek/deepseek-flash"  # run with `pi -p`
    model_claude: str = "claude-haiku-5-5"  # run with `claude -p`
    # Codex's smallest current model (gpt-5.6-luna is "Legacy" in Codex's model
    # cache); supports reasoning up to "max".
    model_codex: str = "gpt-6-luna"  # run with `codex exec`
    codex_reasoning_effort: str = "max"
    # Characters per model call. A chunk is the largest piece held in memory.
    chunk_chars: int = 240_000
    # Concurrent model calls for a manual run. The background worker always
    # runs one at a time.
    manual_jobs: int = 2
    # Heap cap for the Node-based CLIs (pi, claude); codex is a native binary.
    node_max_old_space_mb: int = 1024
    # Seconds before one model call is abandoned (the transcript stays pending).
    call_timeout: float = 900.0
    # ReasoningBank-style failure-to-strategy (Ouyang et al., ICLR 2026): for a
    # failed attempt whose cause the transcript shows, the extractor also emits
    # one GOTCHA phrased as a transferable rule ("When X, avoid Y; do Z").
    # Default OFF: measured neutral. Blinded A/B, 40 real Claude Code chunks,
    # Haiku extractor, Sonnet judge (2026-11-28, scripts/judge_failure_strategy.py):
    # preferred 22 vs 18 (P 0.550, 95% CI [0.400, 0.700], sign-test p 0.636);
    # unsupported-item rate 0.030 -> 0.031; +1.35 items per chunk with the
    # same useful share (0.904 vs 0.898), so more memories, not better ones.
    failure_strategy_enabled: bool = False
    # Times to ask the same model again when its reply has no learnings JSON
    # (pi -p has no schema enforcement, so its reply is free text). Observed
    # 2026-12-09: a pi/deepseek chunk failed this way in the backlog run, then
    # parsed on each of two re-runs (29 and 9 valid learnings). A reply that
    # still fails is saved as extract_failed_chunk<N>.txt in the export folder.
    parse_retries: int = 1
    # Models to retry a chunk with, in order, when the primary model refuses
    # it (a safeguard stop, e.g. a cyber classifier on reverse-engineering
    # work). Comma-separated ``harness:model`` entries, e.g.
    # "claude:claude-opus-4-7,claude:claude-opus-4-6,codex:gpt-6.2-sol". A
    # transcript only uses the entries for its own harness, so a fallback runs
    # on that harness's CLI and provider. Other failures are not retried.
    # Default empty (off): unmeasured. Observed 2026-12-09 on one nnloader
    # export: Haiku refused chunks 2 and 5, claude-opus-4-7 extracted 2 and
    # refused 5, claude-opus-4-6 extracted 5.
    refusal_fallback_models: str = ""
