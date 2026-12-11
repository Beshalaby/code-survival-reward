# Methods and design choices

This file records every methodological choice behind the numbers in the README, with a short reason
for each. Phase numbers match the scripts: Phase 1 builds the labels, Phase 2 covers stats and
baselines, Phase 3 trains the reward model (RQ1), Phase 4 compares it with unit tests (RQ2), and
Phase 5 runs best-of-N reranking (RQ3).

## Data

- **Dataset revision.** SWE-chat v2 release commit `df393df57195593d4227aefc31f691f01d4b81a5`
  (2026-10-02, 17,968 sessions), not `main`. It is the closest release to the paper's September 2026
  snapshot, and `main` can move.
- **Base file.** SWE-chat stores the committed file and the commit diff, not the parent. The parent is
  rebuilt per file by reverse-applying the commit patch to `committed_version`. 2 of about 75k files
  failed this.
- **Replay source.** `commits.agent_changes`, SWE-chat's normalized edit list, is replayed rather than
  raw tool calls, because it is already normalized across agents. Each replayed file is checked
  against SWE-chat's `agent_version`.
- **Split.** Repo-level 80/10/10 split, forks grouped with their source, seed 20261210
  (`src/make_split.py`). 540 / 82 / 85 repos. `data/splits.json` regenerates identically (sha256
  `61ec5852...89aa5`). The test split is used only for the final evaluations in `results/test_evals.log`.

## Labels (Phase 1)

- **Which 65.4% we validate against.** SWE-chat's Eq. 3 code survival rate: surviving agent lines over
  agent lines in the final state. The abstract's 59.4% is Eq. 2 (coding efficiency), a different metric.
- **Line matching.** Follow the paper (Appendix D.2): replay file-modifying edits, diff with
  `difflib.SequenceMatcher`, tag lines as base or agent. The validation number uses this raw version,
  since the paper never mentions normalization. A second label strips trailing whitespace and
  indentation-only changes (`label_norm`). Repo formatters were not run.
- **Turn.** A turn starts at each `user_prompt` row (excluding `is_continuation`), ordered by timestamp.
  System-injected and queue rows do not start turns. An agent change belongs to the last prompt at or
  before its timestamp. Changes with no timestamp (about 31% of commit rows, older format) count in
  commit-level numbers but get no turn label.
- **Per-turn label.** Lines the turn left at its end that appear unchanged (in a difflib matched block)
  in the commit, divided by those lines. Lines a later turn overwrote count as not kept.
- **Edited files missing from the commit.** If the path is under the repo root (derived from matched
  paths in the same commit), all its agent lines count as dropped. Paths under `/.claude/`, `/.git/`,
  `/tmp/` or outside the root are excluded. If no committed file matched, the repo name is used as a
  path segment to find the root. Commits where no root can be found exclude these files. Without this
  rule committed-file survival is about 97%, far from the paper, so the paper must count dropped files
  as human deletions.
- **Fuzzy edit fallback.** When an edit's old text is not in the replayed file (PII redaction or
  drift), anchor on verbatim lines and replace the best window of the same length if its
  character-level difflib ratio is at least 0.8. Replay failures fell from 11,776 to 4,502 files.
- **Replay check.** A file passes if at least 90% of our non-blank agent lines also appear in
  SWE-chat's `agent_version`. 99.42% of committed files pass and 94.37% match exactly.
- **Size cap.** Files over 5,000 lines are skipped (308 committed files), for difflib cost.
- **Duplicate SHAs.** A commit can sit under several checkpoints. Each (sha, file) counts once in
  validation and each (turn, sha, file) once in labels. This removed 36,738 duplicate file rows and
  moved survival on the main population from 73.2% to 67.7%.
- **Turn filter.** A turn is dropped if any commit it touched has a file that failed replay or the
  replay check. 21,729 turns remain (17,963 / 2,131 / 1,635).
- **Validation population.** Checkpoints with one session and one commit, excluding sessions marked
  0% agent code. Coding mode comes from `sessions.agent_percentage`: 0 human-only, at least 99 vibe
  coding (the paper's figure caption; its text says above 99), otherwise collaborative. Result: 67.71%
  vs the paper's 65.4%, with a steady +2.3 point offset across modes. Likely causes: the paper's exact
  filter is unpublished, and 5,777 uncommitted files with no derivable repo root are excluded.
- **Coding-mode caveat.** 1,297 labeled sessions have `agent_percentage` 0, yet our replay finds
  surviving agent lines in 76.95% of them (`results/mode_check.json`), and their `agent_lines` is
  always 0. So 0 looks like "no attribution recorded", and excluding human-only sessions also drops
  some real agent sessions.

## Targets, baselines and statistics (Phase 2)

- **Targets.** Continuous label for Spearman. Binary for AUROC: kept if the label is at least 0.8,
  discarded if at most 0.2, the middle dropped.
- **Baseline A features.** Prompt-time and diff-size features only: log lines, files, any test file,
  prompt length, turn index, prompt intent and pushback annotations, agent. Session mode is reported
  only as a separate leaky variant, since it is computed from the committed outcome.
  `n_uncommitted_files` and `turn_lines_in_final` are never features (they leak the label).
- **Confidence intervals.** Bootstrap over repos, 1,000 resamples, seed 0, for every metric. Paired
  differences resample the same repos for both methods.
- **Baseline B (LLM judge).** OpenAI `gpt-6.2-sol`, reasoning effort `low` (the model rejects
  `minimal` and `none`), `max_completion_tokens` 1000. Input: the user prompt (first 3,000 characters)
  plus the lines the turn left at its end, per file (12,000-character cap). No outcome information.
  Output: an integer from 0 to 100. Run on all 2,131 val turns. One unparseable reply ("sixty") is
  dropped, not repaired, and A, C and size-only are re-scored on the same 2,130 turns in
  `results/baseline_b.json`.

## Reward model (Phase 3)

- **Hardware.** One NVIDIA DGX Spark: aarch64, GB10 GPU (CUDA 13.0), 121 GB unified memory. Plain
  venv on Python 3.12.3, torch 2.14.1+cu130, transformers 5.27.0, peft 0.22.0. bf16 matmul measured at
  92.5 TFLOPS. Hugging Face downloads need `HF_HUB_DISABLE_XET=1` on this network.
- **Rebuild check.** Re-downloading `df393df` and re-running the split, labels, stats and baselines on
  this machine reproduced `results/stats.json` and `results/baselines.json` exactly (apart from the
  recorded commit).
- **Base model.** `Qwen/Qwen2.5-Coder-7B-Instruct` (rev c03e6d35, Apache-2.0): code-specialized, 7B,
  and a plain decoder that transformers and peft fully support on aarch64. Qwen3.5-9B was considered
  but is a multimodal hybrid linear-attention model whose kernels are untested on this GPU, and it is
  about 25% larger.
- **Input format** (`src/rm_format.py`). The user prompt (at most 512 tokens, head and tail kept) plus
  the lines the turn left at its end, per file, as `+` lines. At most 2,048 tokens in total, with the
  diff tail cut. This is the same content the Baseline B judge sees. No surrounding file context,
  because the Phase 4 patches have no pre-patch file text and one format must serve Phases 3 to 5. On a
  1,000-turn train sample the median is 495 tokens and 20% are cut.
- **Architecture and loss.** LoRA r=16, alpha=32, dropout 0.05 on all linear layers, plus a linear
  head on the last token. BCE on the soft survival label, so sigmoid(score) estimates survival.
  Effective batch about 16 turns, AdamW, 5% warmup, cosine decay, gradient clipping 1.0, seed 0,
  gradient checkpointing (without it a 16k-token micro-batch ran out of memory). About 770 tokens per
  second at 25 GiB peak.
- **Learning-rate sweep, cut short.** Planned: lr in {1e-4, 2e-4, 5e-5}, 1 epoch each on a 4,000-turn
  train subset, scored on all of val. To finish sooner, only 1e-4 (val AUROC 0.7269) and 2e-4 (0.7903)
  were run. 5e-5 was never run. `src/rm_full.sh` picked 2e-4 automatically by val AUROC. The final model
  was trained on all of train for 1 epoch instead of 2. Test was never used for any choice.
- **Uncommitted-file check.** Added after the test evaluation and reported in full. About half the
  turns touch a file absent from the commit, and the label counts those lines as dropped.
  `results/rm_uncommitted_check.json` splits the RM metrics by this, on val and test, using the
  existing predictions (no new model, no tuning). It is logged in `results/test_evals.log`.

## RM vs tests (Phase 4)

- **Source.** `nebius/SWE-rebench-openhands-trajectories`, revision 35455389, CC-BY-4.0. 66,666
  OpenHands trajectories with a non-empty patch, 48.15% resolved by the linked PR's tests, 1,736 issues
  with both passing and failing patches (`results/phase4_source.json`). No repo overlaps SWE-chat.
- **RM input.** The `<issue_description>` text of the first user message (OpenHands boilerplate
  removed) and the `+` lines of `model_patch` per file. Known domain shift: these are full issue
  reports, while SWE-chat prompts are conversational follow-ups.
- **Samples.** 3,000 random patches for the overall AUROC, plus up to 2 passing and 2 failing patches
  per both-outcome issue for within-issue pairwise accuracy (`src/phase4_inputs.py`, seed 0).
- **Disagreements.** 25 high-RM-score failing patches and 25 low-RM-score passing patches from the
  random sample's top and bottom quartiles (seed 0). Their categories were assigned by an AI model, not
  a human (`src/disagreement_labels.py`, `results/disagreement_categories.json`).

## Best-of-N reranking (Phase 5)

- **Turn selection** (`src/phase5_select.py`). Structure-only filters, no labels or scores, so
  selection cannot favor a reranker. Test turns with one linked commit, no uncommitted files, 1 to 3
  files, 3 to 300 agent lines. Every file replays exactly to SWE-chat's `agent_version`. The turn is
  the last agent turn to edit each file in that commit. The pre-turn text of all files is at most 60,000
  characters. 373 of 1,635 test turns qualify. 200 were sampled with seed 0, at most 10 per repo.
- **Generation.** `gpt-6-luna`, reasoning effort `low`, temperature 1.0, 8 samples per turn. The model
  sees the request and the pre-turn text of the files the original turn edited, so it is told which
  files to change. It never sees the agent's patch or the committed code. Replies that do not parse
  (215 of 1,600) stay in the pool as empty patches.
- **Metrics, fixed before any test scoring.** Reference: the `+` lines of diff(pre-turn, committed).
  Candidate: the `+` lines of diff(pre-turn, candidate). (1) Exact line F1 over the multiset of
  whitespace-normalized non-blank lines. (2) Fuzzy line F1: soft precision is the mean over candidate
  lines of the best `SequenceMatcher` ratio against any reference line, soft recall the same from the
  reference side, harmonic mean, both empty = 1, one empty = 0. The only earlier test-set look was a
  10-turn exact-F1 sanity check, logged in `results/test_evals.log`.
- **Selectors.** Random (exact expectation over the 8), the RM (highest score), the LLM judge (same
  prompt and model as Baseline B on each candidate's added lines, ties to the lowest index,
  unparseable replies never win), and the oracle (best of 8). No runnable tests exist for SWE-chat
  turns.

## API spend

All paid calls went through a $40 cap check against `costs.csv`. Total spend: $9.07 (Baseline B judge
$4.58, Phase 5 generation $2.53, Phase 5 judge selector $1.97). Prices are list prices from public
aggregators: $2 / $10 per 1M input / output tokens for `gpt-6.2-sol`, $0.10 / $0.50 for `gpt-6-luna`.

## What is not published

SWE-chat is gated and its redistribution terms for derived data are open, so the repository holds no
dataset content: no data files, no turn-level labels, no prompts or code quoted from the dataset, and
no raw judge outputs on dataset turns. `data/splits.json` is regenerated by `src/make_split.py`.

## Traceability of recorded commits

Every results JSON records the git commit its script ran at. The history was rewritten three times
before or after publication (to drop dataset content, to drop a commit with a personal setting, and to
drop working notes), and each rewrite changed commit hashes. `docs/commit-map.tsv` maps every recorded
hash that still has a known equivalent to its current commit; 9 results files resolve this way. Eight
files (`baseline_b`, `baselines`, `mode_check`, `phase4_source`, `phase5_selection`, `split_summary`,
`stats`, `survival_validation`) record six hashes from before the first rewrite, which no longer exist;
the map lists them as unresolved. A clean-checkout re-run of the current code reproduced six of them exactly apart from the recorded
commit (`split_summary`, `survival_validation`, `stats`, `phase5_selection`, `phase4_source`, and
`baselines` except its LLM-judge entry, which comes from local raw judge outputs). `baseline_b` (paid
API outputs) and `mode_check` were not re-run.
