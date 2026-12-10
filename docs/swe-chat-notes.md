# SWE-chat notes (paper + dataset card)

Sources read on 2026-12-10:
- Paper: arXiv 2604.20779v2, "SWE-chat: Coding Agent Interactions From Real Users in the Wild" (Baumann, Padmakumar, Li, Yang, Yang, Koyejo), COLM 2026.
- Dataset card: huggingface.co/datasets/SALT-NLP/SWE-chat.

**Caveat:** this machine's network blocks arxiv.org and huggingface.co, so both were read through a
web-reader tool that returns a model-written summary, not the raw text. The last ~18k characters of
the paper PDF and ~2k of the card were not read. Every item marked (verify) must be checked against
the PDF and the live card before Phase 1 relies on it.

## Dataset (card, live v2 release)
- License: **odc-by** (Open Data Commons Attribution). Gated: accept a contact-sharing form on HF.
  Redistribution of derived labels still needs Bassil's call (hard rule), but odc-by is permissive.
- Collected from public GitHub repos that use the Entire.io CLI, which checkpoints agent sessions
  on a metadata branch (`entire/checkpoints/v1`).
- Agents: Claude Code, Codex, Gemini CLI, Cursor, OpenCode, Copilot CLI, Factory Droid, Pi.
  Claude Code is 68.8% of v2 sessions (85% in v1).
- PII redaction with Presidio + TruffleHog. Dedup by session_id (keep highest output_tokens).

| Table | Rows (card) | Key |
|---|---|---|
| repositories | 707 | repo_id |
| sessions | 17,968 | session_id |
| session_logs | 17,968 | session_id |
| checkpoints | 54,918 | checkpoint_pk |
| commits | 62,333 | (checkpoint_pk, commit_sha) |
| conversations | 11,607,572 entries (229,909 user prompts) | turn_id |
| subagent_tasks / conversations_subagents | 546 / 8,673 | |
| skill_definitions / skill_invocations | 3,523 / 12,243 | |
| context_events | 80,958 | |
| transcripts/ (raw JSONL) | 17,819 files | |

Key columns (from card; real names to be confirmed in docs/schema.md):
- conversations: session_id, turn_number, conversation_turn_number, role, turn_type,
  is_conversational, content, model, timestamp, token counts, tool_name, file_path, command,
  category, bash_category, agent, strategy, language. Note: "turn_id" here is one transcript
  entry, NOT our notion of a turn.
- sessions: repo_id, user_id, agent, strategy, branch, created_at, tokens, attribution fields,
  tool counts, duration_seconds, turn_count, model, kind, summary fields.
- checkpoints / commits: ids, author, diff totals, `agent_changes`, `file_attribution`
  (agent_only / human_only / mixed), `patch`, `status`.
- Attribution fields: agent_lines, human_added, human_modified, human_removed, total_committed,
  agent_percentage, `attribution_metric_version` (legacy additions-only vs. newer changed-lines),
  and `prompt_attributions` (per-prompt line counts). The card says these come from Entire's
  recorded metadata, not from parsing tool calls.
- The card has no explicit "survival" field. Survival must be computed by replaying edits.

## Survival metrics (paper, Appendix D.2)
Replay every file-modifying tool call (write/edit) in order. Track three states: base (parent
commit), agent edits, committed version. After each call, diff old vs. new file with Python
`difflib.SequenceMatcher`; tag each line `base` or `agent`.
- Eq. 1, agent-authored %: surviving agent lines / total committed lines.
- Eq. 2, **coding efficiency**: surviving agent lines / cumulative agent lines produced
  (self-overwritten lines stay in the denominator). **59.4%** overall. This is the abstract's "59%".
- Eq. 3, **code survival rate**: surviving agent lines / agent lines in the final state (net output).
  **65.4%** all modes, 62.6% collaborative, 69.9% vibe coding. This is PROMPT.md's 65.4%.
- Population for Table 3: excludes human-only sessions, and only sessions whose commit lines can
  be unambiguously attributed (47.7% of sessions, App. D.3). (verify)
- Loss breakdown: agent self-overwrite, human overwrite, human deletion (biggest loss). Table 3's
  columns looked inconsistent in the summary (59.4 + 8.1 + 29.8 = 97.3). (verify)
- Not specified: whitespace handling, matching beyond difflib. Concurrent human+agent edits to a
  file can give inconsistent attribution. Semantic survival is not captured.
- Deletion audit: of 100 deleted agent snippets, 92 never reappeared.
- v1 to v2: coding efficiency went from 44.3% to 59.4%.

## Linking
A session can span several commits and a commit can draw on several sessions; ambiguous cases are
excluded from commit-level analysis. The exact session-checkpoint join key is not described (verify
in schema).

## Coding modes (per session, by agent-authored share of committed lines)
- Human-only: 0% (25.0% of sessions)
- Collaborative: >0% and <99% (33.9%)
- Vibe coding: >=99% (41.1%). Paper text says ">99%", figure says ">=99%". We use >=99% (see DECISIONS).

## LLM annotations
- prompt_intent: create new code, refactor, debug, understand, connect, git, test, other (kappa 0.709).
- prompt_pushback: correction, rejection, failure report, non-pushback (binary kappa 0.888).
- user_persona: expert nitpicker, vague requester, mind changer, other.
- session_success: 0-100 (mean 73.2; human-human ICC 0.503). Baseline C uses this.
- repo_type_domain, repo_type_audience.
