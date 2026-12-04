---
name: simba-memory
description: Recover prior project decisions, fixes, and transcript evidence with Simba. Use when earlier work can change an answer or when the user asks to recall, verify, or save a durable project learning.
---

# Simba Memory

Use the injected `<recalled-memories>` and `<rlm-pointers>` first. For a saved Simba record or its ID, use `simba memory recall` directly when the injected context lacks the answer or ID. A memory is a lead. Use the transcript for exact quotes or historical decisions and current files for current behavior.

Use the installed `simba` command directly for lookups. If it is unavailable, report that limitation. Keep the checkout and its environment read-only during retrieval.

| Need | Tool |
| --- | --- |
| Find prior decisions, fixes, or failure patterns by meaning | Run `simba memory recall --limit 5 "question with project terms"` in the active checkout. The CLI shows memory IDs. |
| Verify an exact claim in a known transcript | Call `rlm_grep` on the known or offered transcript ID with a distinctive term. Use an offset from a hit with `rlm_window` for surrounding text or `rlm_peek` for an exact range. Use the host's registered name when it prefixes the tool. |
| Find exact text across indexed sessions without a pointer | Use `sessions_search` and `sessions_read` if Codex exposes them and they are enabled. Otherwise run `simba sessions search --project-path "$PWD" --limit 5 --json "distinctive text"`. If the originating checkout is known, use its recorded path. Keep the search project-scoped. An index miss is a reason to refine the query, not to scan all transcripts. |
| Find a project document or runbook | Use injected QMD context or `qmd search "project terms" -c "collection-name"` with the repository's collection. Verify branch-specific details in the active checkout. |

For follow-up searches, use terms from the strongest hit. Return the requested finding and its memory ID, transcript ID and offset, or file reference when available.

## Store a learning

When the user asks to remember something or the task authorizes capturing a durable learning, check for an existing memory first. Save one verified decision, working solution, or repeatable gotcha per record. Keep the finding short and put its rationale, evidence, and reproduction details in `--context`. The active checkout is the default scope. Add `--session-source` only when the exact source session ID is known. Exclude secrets and sensitive payloads. Use `simba config get memory.max_content_length` if the content cap matters.

```bash
simba memory store --type WORKING_SOLUTION --content 'Verified finding' \
  --context 'Evidence and when it applies'
```

Report the returned status and memory ID when available. For a read-only lookup, use the recall and navigation tools and avoid storage commands. Recall can record ordinary access telemetry.
