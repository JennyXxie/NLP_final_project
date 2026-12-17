#!/usr/bin/env bash
# Stage 5 on Kaggle (CPU): bootstrap CIs + paired tests for the frozen test scores already on main.
#     bash scripts/kaggle_bootstrap.sh
set -euo pipefail
mkdir -p logs/stage5
echo "== bootstrap $(date)"
python scripts/bootstrap_ci.py --n-boot 2000 --seed 0 > logs/stage5/bootstrap.log
tail -n 1 logs/stage5/bootstrap.log
cat results/BOOTSTRAP.md
echo "== done $(date)"
