# code-survival-reward

Research code for training a reward model on **code survival**: the share of a coding agent's lines that a real developer keeps in their next commit. Labels come from [SWE-chat](https://huggingface.co/datasets/SALT-NLP/SWE-chat) (Baumann et al., COLM 2026, [arXiv 2604.20779](https://arxiv.org/abs/2604.20779)), which links real agent sessions to the commits that followed, with line-level human vs. agent authorship.

Work in progress. See `STATUS.md` for where things stand, `DECISIONS.md` for every design choice and its reason, and `LOG.md` for the run history. `PROMPT.md` is the original research plan.

## What's here

| Path | Contents |
|---|---|
| `src/` | Label pipeline (line-provenance replay, per-turn survival labels), split, stats, baselines, judge baseline, Phase 4/5 prep |
| `tests/` | Unit tests for provenance replay and labels (`pytest`) |
| `results/` | Aggregate metrics only (JSON) |
| `figures/` | Survival distribution plots |
| `docs/` | Notes on the SWE-chat schema and survival metrics |

## Results so far

- **Label validation:** our pipeline reproduces SWE-chat's survival rate within a few points (67.7% vs the paper's 65.4%), see `results/survival_validation.json`.
- **Baselines on val (AUROC, kept vs discarded):** feature logistic regression 0.584, LLM judge 0.564, see `results/baselines.json` and `results/baseline_b.json`.
- The survival reward model (Phase 3) needs a GPU and is not trained yet.

## Data

No dataset content is in this repository. SWE-chat is gated on Hugging Face: accept its terms at huggingface.co/datasets/SALT-NLP/SWE-chat and set `HF_TOKEN`, then run `python src/download.py`. The dataset revision is pinned in the scripts (`df393df`). The repo-level split (`data/splits.json`) is regenerated deterministically by `python src/make_split.py` (seed 20261210). Raw LLM-judge outputs on dataset turns are not published.

## Setup

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.lock.txt
pytest tests
```
