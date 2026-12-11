# SWE-chat notes (paper + dataset card)

Sources read on 2026-12-10:
- Paper: arXiv 2604.20779v2, "SWE-chat: Coding Agent Interactions From Real Users in the Wild" (Baumann, Padmakumar, Li, Yang, Yang, Koyejo), COLM 2026.
- Dataset card: huggingface.co/datasets/SALT-NLP/SWE-chat.

**Verification (2026-12-10):** checked against the real arXiv PDF (39 pages, fetched from
arxiv.org/pdf/2604.20779) and the raw dataset card README (HF revision
202b071f18e03c79df5a7287565ce2ebc5ee7756). Items that were marked (verify) are resolved inline
below. See "Verification against the PDF" at the bottom for what changed.

## Dataset (card, live v2 release)
- License: **odc-by** (Open Data Commons Attribution). Gated: accept a contact-sharing form on HF.
  Redistribution of derived labels is an open question, but odc-by is permissive.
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
  **65.4%** all modes, 62.6% collaborative, 69.9% vibe coding. This is the 65.4% we validate against.
- Population for Table 3: excludes human-only sessions, and only sessions whose commit lines can
  be unambiguously attributed (47.7% of sessions, App. D.3). Verified in the PDF.
- Loss breakdown (Table 3 bar, verified on the rendered page): survived 59.4, agent self-overwrite
  8.1, human overwrite unlabeled (thin orange sliver, so about 100 - 97.3 = 2.7 by subtraction),
  human deletion 29.8. Human deletion is the biggest loss.
- Not specified: whitespace handling, matching beyond difflib. Concurrent human+agent edits to a
  file can give inconsistent attribution. Semantic survival is not captured.
- Deletion audit: of 100 deleted agent snippets, 92 never reappeared.
- v1 to v2: coding efficiency went from 44.3% to 59.4%.

## Linking
A session can span several commits and a commit can draw on several sessions; ambiguous cases are
excluded from commit-level analysis (App. D.3, verified). The paper does not give the
session-checkpoint join key; this must come from the real schema (docs/schema.md, still blocked).

## Coding modes (per session, by agent-authored share of committed lines)
- Human-only: 0% (25.0% of sessions)
- Collaborative: >0% and <99% (33.9%)
- Vibe coding: >=99% (41.1%). Paper text says ">99%", figure says ">=99%". We use >=99% (see docs/methods.md).

## LLM annotations
- prompt_intent: create new code, refactor, debug, understand, connect, git, test, other (kappa 0.709).
- prompt_pushback: correction, rejection, failure report, non-pushback (binary kappa 0.888).
- user_persona: expert nitpicker, vague requester, mind changer, other.
- session_success: 0-100 (mean 73.2; human-human ICC 0.503). Baseline C uses this.
- repo_type_domain, repo_type_audience.

## Verification against the PDF (2026-12-10)
Confirmed as written: Eq. 1-3 definitions (App. D.2, p. 21-22), difflib.SequenceMatcher replay with
base/agent tags, Table 3 values (59.4 / 65.4 all modes, 55.9 / 62.6 collaborative, 65.0 / 69.9 vibe),
47.7% unambiguous sessions (D.3), 92/100 deleted snippets never reappeared (plus 4 reappeared with few
changes, 4 partly similar), v1 to v2 efficiency 44.3% to 59.4%, kappas 0.709 and 0.888, mean
session success 73.2, mode shares 25.0 / 33.9 / 41.1.

New or corrected:
- **Data snapshot.** Paper results are for SWE-chat "as of September 2026" (App. B). The live HF
  release may have grown since, so our recomputed survival can differ from 65.4% for that reason alone.
- **Table 3 internal check.** If survival rate = survived / (all agent lines - self-overwrites), the bar
  gives 59.4 / (100 - 8.1) = 64.6%, not 65.4%. Same gap for collaborative (61.6 vs 62.6) and vibe
  (69.3 vs 69.9). So the paper probably aggregates Eq. 3 differently from Eq. 2 (for example per
  commit then averaged, or a different denominator set). Phase 1 validation should report both a
  pooled and a per-commit-averaged version and see which lands near 65.4.
- **Vibe boundary.** The paper is inconsistent in three places: intro says ">99%", Sec 3 text says
  "more than 99%" and "<99%" for collaborative, and Figure 5's caption says ">= 99%". Keep >= 99%.
- **Whitespace.** The paper does not mention whitespace or formatter normalization anywhere.
  Our normalized score is an addition; report the unnormalized score as the paper-comparable one.
- **License.** Ethics statement: only repositories whose licenses allow redistribution are included.
  Card license odc-by. Redistribution of derived labels is still an open question.
- **Gating.** HF API reports `gated: auto` (automatic approval after accepting the terms). Data files
  return 401 without a token.
