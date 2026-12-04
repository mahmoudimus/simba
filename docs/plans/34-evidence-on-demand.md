# Simba Evidence on Demand

## Borrow decisions

| Source | Take | Leave out of the first slice |
| --- | --- | --- |
| [Hatchery](https://hatchery.build/blog/the-bitter-lesson-for-agent-memory) | Search source text across sessions, open an evidence hit and its neighbors, then refine. | Arbitrary SQL and recursion. Check whether bounded text search suffices. |
| [Billion Context](https://github.com/ranxianglei/billion-context) | Its current-chat fold recovery remains the first choice for folded current context. | No changes to the proxy, compaction, rule sync, or fold extraction. |
| [pi-vcc](https://github.com/sting8k/pi-vcc) | Expand a compact reference instead of injecting the underlying transcript. | No new compaction algorithm. |
| [pi-posthorse](https://github.com/fitchmultz/pi-posthorse) | Preserve original task and completion criteria verbatim when testing post-fold continuation. | No change to host rollover in this slice. |
| [Agent Beacon](https://docs.beacon.sh/concepts/beacon-skills) | Use inspectable source references. Retain explicit review before promoting curator drafts. | No new collector, cloud forwarding, or auto-store. |
| [Letta](https://www.letta.com/blog/benchmarking-ai-agent-memory/) | Compare iterative evidence access with a one-shot lookup. | Do not treat Letta's embedded-file search result as a pure grep result. |

## First slice

Opt in with `sessions.evidence_enabled`. The RLM MCP server searches its own
checkout's existing FTS5 sidecar, read-only. The hook advertises the tools but
does not query the sidecar. It does not export, reindex, or inject transcripts.

Search returns up to eight snippets. Read returns at most five indexed messages
of up to 768 characters each; an offset pages the selected message. This is the
existing parsed message projection, not a byte-for-byte replay of the source.
IDs refer to the local index and may go stale after reindexing. The search and
read predicates require exactly the canonical checkout path. Rows with missing
or differently spelled paths, or exports skipped by the indexer, are not covered;
an empty result does not establish that the event did not happen.

## Evidence gates

1. Offline smoke: `.venv/bin/python -m pytest tests/sessions/test_evidence.py tests/neuron/test_rlm_tools.py tests/hooks/test_user_prompt_submit.py -q`.
   The migration fixture compares an empty memory-pointer baseline with a raw
   search miss, a refined hit, and a neighbor read. Scope, no-answer behavior,
   default-off behavior, and output limits have separate assertions. This is
   a deterministic capability check, not proof that a model chooses the tools.
2. Agent replay before default-on: compare Bili alone with Bili plus the new
   tools using the same model, prompt, and budget. Include both an omitted folded
   detail and a correction in another session; do not tell the model which tool
   to call. Record correct tool choice, supported answer, per-case wins/losses,
   calls, returned tokens, p95 latency, and peak RSS. Include a scoped JSONL grep
   baseline and a one-lookup limit to isolate the value of iterative search.
3. Treat scope failures as release blockers. Measure large artifacts and bound
   total tool output per turn before broad rollout. No endpoint may auto-store.
4. Keep the [Gbrain retrieval comparison](32-longmemeval-s-eval-discipline.md)
   independent of this agent answer-quality comparison.
