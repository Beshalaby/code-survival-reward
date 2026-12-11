#!/bin/bash
# Phase 3 sweep (docs/methods.md): learning rate on a 4,000-turn train subset, 1 epoch each,
# scored on all of val. The best lr by val AUROC is then trained on all of train (rm_full.sh).
set -e
cd "$(dirname "$0")/.."
. .venv/bin/activate
M=Qwen/Qwen2.5-Coder-7B-Instruct
for LR in 1e-4 2e-4 5e-5; do
  [ -f results/rm_runs/sweep_lr$LR.json ] && continue
  python -I src/rm_train.py --model $M --run sweep_lr$LR --lr $LR --epochs 1 --limit_train 4000 --max_len 2048
done
echo SWEEP_DONE
