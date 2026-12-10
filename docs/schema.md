# SWE-chat schema (DRAFT from the dataset card)

**Status:** written from the raw dataset card (HF revision 202b071f18e03c79df5a7287565ce2ebc5ee7756,
copy in `docs/swe-chat-card-202b071.md`). Column names, dtypes and example rows still need confirming
against the real parquet files once HF_TOKEN works (NEEDS_BASSIL 1). Example rows are not filled in yet.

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
1. Commits carry a unified diff, not full files. The parent file content is not in the dataset, and
   github.com is not reachable from this environment (api.github.com is, but rate limited). So a full
   Appendix D.2 replay from the base file is not possible here for Edit-style calls.
2. Workable without the base: an agent line that survives into a commit must show up as a `+` line in
   that commit's patch for that file (it is new relative to the parent). So per turn:
   survived = agent lines in the turn's final state that match a `+` line of the linked commit patch.
3. Turn boundary: a `user_prompt` row (excluding `system_injected`, and handling queued prompts) up to
   the next one. `agent_changes.change_position` and conversations `turn_number` must be reconciled.
4. Unambiguous population: checkpoints with session_count = 1, commit_link_status = linked, and commit
   status = ok, mirroring App. D.3. The exact filter the authors used is not published.
