# SWE-chat schema (DRAFT from the dataset card)

**Status:** written from the dataset card, then checked against the real parquet files at the pinned
revision df393df (run 2). Column names for repositories, sessions and checkpoints match the card
exactly. Sizes: commits.parquet 5.1 GB (1,247 row groups, 62,333 rows), conversations.parquet 6.4 GB
(1,161 row groups, 11,607,572 rows). Example rows are not copied here because they hold user code.

## Facts found on the real data (run 2)
- `commits.file_attribution` is JSON keyed by repo-relative path. Each value has `attribution`,
  `agent_version` (SWE-chat's own replay of the agent's final file) and `committed_version` (the
  full committed file). One extra entry per row can hold a summary instead (`total_committed_lines`,
  `files_matched_by_name`, ...). This column is 9.4 GB uncompressed; a few rows are ~100 MB each,
  so read it in small batches.
- `commits.agent_changes` is a JSON list. Keys: tool_name (Edit 63%, apply_patch 22%, Write 12%,
  edit, write), file_path (absolute path on the user's machine), old_string/new_string, content
  (Write, some apply_patch), structured_patch (Claude Code hunks), session_id, change_position,
  timestamp. About 31% of rows have no session_id/timestamp on any change (older format).
- Many commit rows have `agent_changes = "[]"`.
- checkpoints: session_count 1 for 43,217 of 54,918; commit_count 0 for 21,697 (not_found).
- conversations: 229,909 user_prompt rows, 60,416 system_injected, 474,964 queue_operation.

## Join graph (card)
- repositories.repo_id 1-N checkpoints.repo_id
- checkpoints N-M sessions: `checkpoints.session_pks` (JSON list) and `sessions.checkpoint_ids` (JSON list)
- checkpoints.checkpoint_pk 1-N commits.checkpoint_pk; a commit row key is (checkpoint_pk, commit_sha)
- sessions.session_id 1-N conversations.session_id (also 1-1 session_logs)
- `conversations.turn_id` = `{session_id}#{turn_number}` is ONE ROW (a tool call, a prompt...), not our turn.

## Columns the label pipeline needs
**conversations** (one row per transcript block)
- session_id, checkpoint_pk, repo_id, turn_number (0-based over all rows), timestamp
- role, turn_type (`user_prompt`, `system_injected`, `assistant_response`, `tool_use`, `tool_result`, ...)
- content, tool_name (`Write`, `Edit`, ...), tool_call_id, file_path, tool_input_json (full tool input)
- queue_op_subtype (queued user prompts: delivered vs discarded)
- prompt_intent, prompt_pushback (LLM annotations on user_prompt rows)
- agent, strategy, language

**sessions**
- session_id, repo_id, canonical_checkpoint_pk, checkpoint_ids, agent, model, kind
- Entire attribution: agent_lines, human_added/modified/removed, total_committed, total_lines_changed,
  agent_percentage, attribution_metric_version (2 = changed-lines denominator), prompt_attributions (JSON,
  per prompt/checkpoint: agent_lines_added/removed, user_lines_added/removed)
- session_success (string 0-100), user_persona
- compact_transcript_delta_only (do not treat those compact transcripts as complete)

**checkpoints**
- checkpoint_pk, session_pks, session_count, commit_shas, commit_count, commit_link_status (`linked`, ...)
- cp_combined_* attribution, imported (commit-less), has_review, has_investigation

**commits**
- checkpoint_pk, commit_sha, commit_index, author_date, is_agent_author, status (`ok` only is usable)
- patch (full unified diff), numstat, files_changed
- agent_changes (JSON: the agent's file-modifying tool calls, with session_id and change_position)
- file_attribution (JSON per file: agent_only / human_only / mixed)

**repositories**
- repo_id, is_fork, license_type, repo_type_domain, repo_type_audience

## Implications for labels (to confirm on real data)
1. The parent file is not stored, but `committed_version` plus the commit `patch` rebuild it exactly
   (reverse-apply the hunks). So the full App. D.2 three-state replay is possible (run 2 pipeline),
   and the run-1 idea of matching only `+` lines is no longer needed.
2. `agent_version` lets us check our replay file by file (`replay_ok`).
3. Turn boundary: a `user_prompt` row (excluding `system_injected`, and handling queued prompts) up to
   the next one. `agent_changes.change_position` and conversations `turn_number` must be reconciled.
4. Unambiguous population: checkpoints with session_count = 1, commit_link_status = linked, and commit
   status = ok, mirroring App. D.3. The exact filter the authors used is not published.
