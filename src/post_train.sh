#!/bin/bash
# After the final RM finishes (rm_full.sh): one test eval, then Phase 4 and Phase 5 scoring and analysis.
set -e
cd "$(dirname "$0")/.."
. .venv/bin/activate
until grep -q FULL_DONE logs/rm_full.log; do sleep 60; done
CK=$(ls -d checkpoints/full_lr*/epoch1 | head -1)
echo "ckpt $CK"
python -I src/rm_test.py --ckpt $CK
python -I src/rm_score.py --ckpt $CK --inp data/phase5_rm_inputs.jsonl --out data/phase5_rm_scores.jsonl
python -I src/phase5_bestofn.py --analyze --ckpt $CK
python -I src/rm_score.py --ckpt $CK --inp data/phase4_inputs.jsonl --out data/phase4_scores.jsonl
python -I src/phase4_analyze.py
echo POST_DONE
