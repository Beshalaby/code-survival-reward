# Code survival as a reward: a reward model trained on what developers keep

Research code for training a reward model on **code survival**: the share of a coding agent's lines that a real developer keeps in their next commit. Labels come from [SWE-chat](https://huggingface.co/datasets/SALT-NLP/SWE-chat) (Baumann et al., COLM 2026, [arXiv 2604.20779](https://arxiv.org/abs/2604.20779)), which links real agent sessions to the commits that followed, with line-level human vs. agent authorship.

Every number links to the results file that holds it. Nothing here is estimated by hand. Every
design choice and its reason is in docs/methods.md. Scripts and commands to reproduce each number are
at the end of this README.

## 1. The question

Coding agents are trained with rewards from unit tests. Tests say whether code runs. They don't say
whether the person who asked for it wanted it. This project tests a different reward: code survival,
the share of an agent's lines that the developer still has in their next commit.

SWE-chat (Baumann et al., COLM 2026) measured survival on real agent sessions and suggested it as a
training signal. As far as we found, nobody had trained on it. We ask three questions:

- **RQ1.** Can a model predict, from the request and the diff, whether a developer will keep an agent's code?
- **RQ2.** How does that prediction line up with unit tests?
- **RQ3.** Does picking among candidate patches with it select code closer to what the developer kept?

## 2. Data

SWE-chat v2 at revision `df393df` (17,968 sessions, 707 repos). It links each session to the commits
that followed and stores the agent's edits plus the committed file versions.

**Turns and labels.** A turn is one user prompt plus everything the agent does until the next prompt.
We replay the agent's edits with line provenance (the paper's Appendix D.2 method), take the lines
each turn left at its end, and check which of them appear unchanged in the linked commit. The label
is the kept share. Turns where the replay fails its checks are dropped. That leaves 21,729 labeled
turns from 6,234 sessions in 525 repos (results/stats.json).

**Validation against the paper.** On the paper's population our pipeline gives a survival rate of
67.71% against the paper's 65.4%. Collaborative sessions give 64.89% (paper 62.6%) and vibe-coding
sessions 72.29% (paper 69.9%) (results/survival_validation.json). The offset is a steady +2.3
points. Our best explanation is that the paper's exact session filter isn't published, and that we
exclude some uncommitted files whose repo root we can't derive (docs/methods.md).

**Manual spot check.** Bassil reviewed 20 random train turns (prompt, the agent's lines, which were kept, and the label) and judged all 20 labels correct (results/spotcheck_review.json). This was one overall verdict, not per-turn notes, and 20 turns is a small sample.

**Label shape.** Survival is bimodal. The mean is 0.7033 and the median 1.0. 67.27% of turns keep at
least 80% of their lines, and 25.99% keep at most 20% (results/stats.json). Small diffs are not
clearly kept more often: Spearman between label and turn size is -0.1334.

**Split.** Train, val and test are split by repo, with forks grouped with their source. That gives
540 / 82 / 85 repos (results/split_summary.json) and 17,963 / 2,131 / 1,635 labeled turns. The test
split was used only for the final evaluations logged in results/test_evals.log.

## 3. Baselines (val)

Binary target: kept (label >= 0.8) vs discarded (label <= 0.2), with the middle dropped for AUROC.
CIs come from 1,000 bootstrap resamples of repos.

| Method | Val AUROC [95% CI] | Source |
|---|---|---|
| Diff size alone | 0.5085 | results/baselines.json |
| A: logistic regression on simple features | 0.584 [0.531, 0.6327] | results/baselines.json |
| B: LLM judge (GPT-6.2 Sol) | 0.5642 [0.5143, 0.6194] | results/baseline_b.json |
| C: SWE-chat session success rating | 0.6249 [0.5498, 0.6903] | results/baselines.json |

A strong LLM judge asked "would the developer keep this?" does no better than a logistic regression
on diff size and prompt features.

## 4. Method: the survival reward model

- Base model: Qwen2.5-Coder-7B-Instruct, LoRA (r = 16) on all linear layers, plus a linear head on
  the last token. Trained with BCE on the soft survival label (docs/methods.md).
- Input: the user's request (up to 512 tokens) and the lines the turn added, per file, up to 2,048
  tokens in total. No outcome information goes in.
- Learning rate chosen on val. The sweep was cut short for time: two of three planned settings
  finished (docs/methods.md).
- Trained on one NVIDIA DGX Spark (GB10) at about 770 tokens per second.

Early signal: a model trained on only 4,000 train turns reached val AUROC 0.7269 [0.654, 0.7934]
(results/rm_runs/sweep_lr1e-4.json).

## 5. Results

### RQ1: predicting survival on held-out repos

One test evaluation, 1,635 turns from 67 test repos (results/rm_test.json, logged in results/test_evals.log).
The checkpoint was picked on val (val AUROC 0.8804, results/rm_runs/full_lr0.0002.json).

| Method (test) | AUROC [95% CI] | Spearman |
|---|---|---|
| Survival RM | 0.8905 [0.8562, 0.9126] | 0.5091 |
| A: feature logistic regression | 0.603 [0.5097, 0.6746] | 0.1267 |
| C: session success rating | 0.6343 [0.5449, 0.6953] | 0.1664 |
| Diff size alone (smaller = kept) | 0.5022 [0.4257, 0.5734] | 0.1423 |

Paired AUROC differences, bootstrapped over repos: RM minus A +0.2875 [0.2124, 0.3762], RM minus C
+0.2562 [0.181, 0.3424], RM minus size +0.3883 [0.3195, 0.4561].

**Where the accuracy comes from.** About half of all turns edit at least one file that never reaches
the commit. The label counts those lines as dropped, so these turns have much lower labels: mean 0.4468
on test, against 0.9276 for turns where every file was committed. Much of the RM's accuracy comes from
spotting these turns. Within each group (results/rm_uncommitted_check.json):

| Test subset | Turns | RM AUROC [95% CI] | "More lines = kept" AUROC |
|---|---|---|---|
| All | 1,635 | 0.8905 [0.8562, 0.9126] | 0.4978 |
| Every file committed | 906 | 0.6739 [0.5803, 0.7585] | 0.7216 [0.6377, 0.7904] |
| Some file not committed | 729 | 0.9221 [0.8947, 0.9418] | 0.5287 |

So the RM is very good at predicting when an agent's work won't make it into the commit at all. When
everything was committed, it is only moderately predictive, and a plain size rule does about as well.
Val shows the same pattern (0.651 vs 0.76). This changes how the headline should be read. The RM
mostly learned "will this change be thrown away", not "which lines will the human rewrite".

### Short-diff check

The RM does not reward small diffs. Its score rises slightly with turn size (Spearman +0.181), and its
AUROC holds within every size bucket: 0.8202 (1-5 lines), 0.9023 (6-20), 0.8952 (21-100) and 0.9247
(101+) (results/rm_test.json). No change to the reward was needed for this check.

### RQ2: survival vs tests

We scored OpenHands patches from SWE-rebench that have a test outcome (results/rm_vs_tests.json).

- On 3,000 randomly sampled patches from 1,035 repos (47.53% pass), the RM score barely predicts
  passing: AUROC 0.5199 [0.4937, 0.5491]. Patch size alone does a bit better (0.5737).
- Within the same issue (1,736 issues with both passing and failing patches), the RM ranks the passing
  patch higher 49.6% of the time [47.85, 51.07], which is chance.

Survival, as this RM learned it, carries nearly no information about test correctness on this data.
Two readings fit. The signals may be close to independent, which would make survival a complement to
tests rather than a substitute. Or the domain shift, from conversational SWE-chat requests to full
issue reports, may break the RM. We categorized 50 disagreements, 25 per direction (results/disagreement_categories.json).
These categories were assigned by an AI model (Claude) and have not been reviewed by a human.

- **High RM score, tests fail (25).** 24 are RM misses. The patch is dominated by a leftover
  verification or debug script (for example a "comprehensive_test.py") that the agent wrote and never
  removed. The RM scores this long, tidy-looking code highly even though the fix itself fails. 1 is unclear.
- **Low RM score, tests pass (25).** 11 are test gaps. The tests pass, but the patch adds an agent
  artifact, such as a task-list file or a copy of the issue text, that a developer would likely delete.
  12 are RM misses on small, focused, correct fixes. 1 is scope creep (an unrelated version bump) and 1 is unclear.

So the RM misses in both directions, and one failure mode stands out: it rewards long scratch code.
It also catches junk files that tests ignore, which is the kind of signal survival is supposed to add.

### RQ3: best-of-8 reranking

200 held-out test turns from 48 repos, 8 GPT-6 Luna candidates each (results/bestofn.json).

| Selector | Exact line F1 | Fuzzy line F1 |
|---|---|---|
| Random (expected) | 0.1309 [0.094, 0.1778] | 0.4325 [0.3943, 0.4741] |
| LLM judge (GPT-6.2 Sol) | 0.1312 [0.0934, 0.1771] | 0.4245 [0.3848, 0.4671] |
| Survival RM | 0.1302 [0.092, 0.1812] | 0.4641 [0.4252, 0.5046] |
| Oracle (best of 8) | 0.1896 [0.149, 0.2425] | 0.521 [0.4841, 0.5636] |
| Original agent's patch (reference) | 0.9602 | 0.9817 |

RM minus random: exact F1 -0.0007 [-0.014, 0.012]; fuzzy F1 +0.0316 [0.0126, 0.0492]. On fuzzy F1 the
RM's pick beats a random candidate 54.94% of the time. It closes about a third of the gap from random
to oracle on fuzzy F1 and none of it on exact F1. It picked an empty patch in 9.5% of turns. These
turns all have every file committed by construction, which is the setting where the RM is weakest
(RQ1). The LLM judge picked no better than random (fuzzy F1 0.4245); RM minus judge is +0.0396
[0.0192, 0.0599].

## 6. Limitations

- Small scale: one 7B model, LoRA, one seed, a shortened learning-rate sweep.
- The population is opted-in early adopters working on public repos. The SWE-chat paper reports that most sessions use Claude Code.
- Label noise (the 20-turn spot check found no errors, but it is small): survival counts a line as dropped even when the human rewrote it for reasons unrelated
  to quality. The replay can't attribute some edits, and those turns are dropped.
- Repo formatters were not run. Whitespace normalization moved survival by under 1 point.
- Phase 4 has a domain shift: issue reports and OpenHands patches, not conversational follow-ups.
- The Phase 5 candidates see only the files the original turn edited, so the task is easier than real
  agent work. Exact line F1 is harsh on free-form generations.

## 7. Next steps

- Separate the two signals: train on "will the file be committed" and "are the committed lines
  kept" as two targets, and report the second on its own.
- Stronger committed-only RM: add file context and per-repo or per-user baselines, and compare against
  the size rule directly.
- Long-term survival from public repo history, as a second label.
- RL training on the reward only after the committed-only signal beats simple heuristics.

## Repository

Script and results names use phase numbers: Phase 1 builds the labels, Phase 2 covers stats and baselines, Phase 3 trains the reward model (RQ1), Phase 4 compares it with unit tests (RQ2), and Phase 5 runs best-of-8 reranking (RQ3).

| Path | Contents |
|---|---|
| `src/` | Label pipeline (line-provenance replay, per-turn survival labels), split, stats, baselines, judge baseline, Phase 4/5 prep |
| `tests/` | Unit tests for provenance replay and labels (`pytest`) |
| `results/` | Aggregate metrics only (JSON) |
| `figures/` | Survival distribution plots |
| `docs/` | Methods and design choices (`methods.md`), notes on the SWE-chat schema and paper, commit map |

## Getting the data

No dataset content is in this repository. SWE-chat is gated on Hugging Face: accept its terms at huggingface.co/datasets/SALT-NLP/SWE-chat and set `HF_TOKEN`, then run `python src/download.py`. The dataset revision is pinned in the scripts (`df393df`). The repo-level split (`data/splits.json`) is regenerated deterministically by `python src/make_split.py` (seed 20261210). Raw LLM-judge outputs on dataset turns are not published.

## Setup

Tested on an NVIDIA DGX Spark (aarch64, GB10, CUDA 13) with Python 3.12:

```
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install pandas pyarrow datasets huggingface_hub scikit-learn matplotlib transformers peft trl accelerate unidiff black pytest scipy
pytest tests
```

`requirements.lock.txt` lists the exact versions from the first (x86_64) environment.

## Reproduce every number

Run from the repo root, in order. Set `HF_HUB_DISABLE_XET=1` if Hugging Face downloads stall.

| Step | Command | Writes |
|---|---|---|
| Data (gated, needs `hf auth login`) | `python -I src/download.py` | data/raw/ |
| Split | `python -I src/make_split.py` | data/splits.json, results/split_summary.json |
| Labels | `python -I src/build_labels.py --workers 16 && python -I src/make_turn_table.py` | data/turn_labels.parquet |
| Validation vs paper | `python -I src/validate_survival.py` | results/survival_validation.json |
| Stats | `python -I src/stats.py` | results/stats.json, figures/ |
| Baselines A, C | `python -I src/baselines.py` | results/baselines.json |
| Baseline B (paid API) | `src/turn_diffs.py`, `src/baseline_b_judge.py`, `src/score_baseline_b.py` | results/baseline_b.json |
| RM inputs | `python -I src/rm_inputs.py` | data/rm_inputs.jsonl |
| RM sweep and final training (GPU, ~7 h) | `src/rm_sweep.sh`, `src/rm_full.sh` | results/rm_runs/, checkpoints/ |
| Test eval (run once) | `python -I src/rm_test.py --ckpt checkpoints/full_lr0.0002/epoch1` | results/rm_test.json |
| Uncommitted-file check | `python -I src/rm_uncommitted_check.py` | results/rm_uncommitted_check.json |
| Phase 4 | `src/phase4_prep.py`, `src/phase4_inputs.py`, `src/rm_score.py`, `src/phase4_analyze.py` | results/phase4_source.json, results/rm_vs_tests.json |
| Phase 5 | `src/phase5_select.py`, `src/phase5_generate.py` (paid), `src/phase5_bestofn.py --build`, `src/rm_score.py`, `src/phase5_bestofn.py --analyze` | results/phase5_selection.json, results/bestofn.json |

`src/post_train.sh` chains the test eval and the Phase 4/5 scoring after training.
