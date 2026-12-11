#!/bin/bash
# Phase 3 final training (DECISIONS run 6): waits for the sweep, picks the lr with the best val
# AUROC from results/rm_runs/sweep_lr*.json, trains on all of train for 1 epoch (val scored and
# checkpoint saved). Sweep cut short for time on 2026-12-11; see DECISIONS run 6.
set -e
cd "$(dirname "$0")/.."
. .venv/bin/activate
while pgrep -f "rm_train.py .*--run sweep_" >/dev/null; do sleep 30; done
LR=$(python -I -c "
import json,glob
r=[(json.load(open(f))['epochs'][-1]['auroc'], json.load(open(f))['config']['lr']) for f in glob.glob('results/rm_runs/sweep_lr*.json')]
print(max(r)[1])")
echo "best lr $LR"
python -I src/rm_train.py --model Qwen/Qwen2.5-Coder-7B-Instruct --run full_lr$LR --lr $LR --epochs 1 --max_len 2048
echo FULL_DONE
