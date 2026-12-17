#!/usr/bin/env bash
# Stage 5b on Kaggle (CPU): factor effects (H1-H4), subset AUROCs and examples from the frozen test scores on main.
#     bash scripts/kaggle_analysis.sh
set -euo pipefail
mkdir -p logs/stage5
echo "== analysis $(date)"
python scripts/analysis_extra.py --n-boot 2000 --seed 0 > logs/stage5/analysis_extra.log
tail -n 1 logs/stage5/analysis_extra.log
sha256sum results/factor_effects.csv results/subset_auroc.csv results/analysis_examples.jsonl
echo "== done $(date)"
