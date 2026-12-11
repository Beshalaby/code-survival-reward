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

## Results

See `REPORT.md` for the full writeup. Headline numbers (each from the named file):

- **Label validation:** survival 67.7% vs the paper's 65.4% (`results/survival_validation.json`).
- **Survival RM on held-out test repos:** AUROC 0.891 [0.856, 0.913] vs 0.603 (feature logistic regression) and 0.634 (session success) (`results/rm_test.json`). On turns where every file was committed it is 0.674, close to a diff-size rule at 0.722 (`results/rm_uncommitted_check.json`).
- **RM vs unit tests (SWE-rebench patches):** AUROC 0.520, so nearly independent (`results/rm_vs_tests.json`).
- **Best-of-8 reranking:** fuzzy line F1 0.464 (RM pick) vs 0.433 (random) (`results/bestofn.json`).

## Data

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
