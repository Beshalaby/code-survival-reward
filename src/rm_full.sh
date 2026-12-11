#!/bin/bash
# Phase 3 final training (DECISIONS run 6): waits for the sweep, picks the lr with the best val
# AUROC from results/rm_runs/sweep_lr*.json, trains on all of train for 2 epochs (val scored and
# checkpoint saved after each epoch; the better epoch on val is the one used for test).
set -e
cd "$(dirname "$0")/.."
. .venv/bin/activate
until grep -q SWEEP_DONE logs/rm_sweep.log; do sleep 60; done
LR=$(python -I -c "
import json,glob
r=[(json.load(open(f))['epochs'][-1]['auroc'], json.load(open(f))['config']['lr']) for f in glob.glob('results/rm_runs/sweep_lr*.json')]
print(max(r)[1])")
echo "best lr $LR"
python -I src/rm_train.py --model Qwen/Qwen2.5-Coder-7B-Instruct --run full_lr$LR --lr $LR --epochs 2 --max_len 2048
echo FULL_DONE
