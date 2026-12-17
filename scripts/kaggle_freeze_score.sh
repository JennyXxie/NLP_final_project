#!/usr/bin/env bash
# Stage 4 run 2 of 2 on Kaggle: freeze the run-1 probes, then score every test set ONCE.
#     bash scripts/kaggle_freeze_score.sh [run-1 NLP_final_project folder; default: found under /kaggle/input]
# Reads run 1's hidden states in place (read-only input, nothing large is copied) and copies its
# probes, diagnostics and logs here, so this version's output holds everything except hidden states.
set -euo pipefail
R1=${1:-}
if [ -z "$R1" ]; then          # default: find the attached run-1 notebook output under /kaggle/input
  f=$(find /kaggle/input -path '*outputs/probes/selection_log.csv' 2>/dev/null | head -n 1)
  [ -n "$f" ] || { echo "no run-1 output with outputs/probes/selection_log.csv under /kaggle/input"; exit 1; }
  R1=$(dirname "$(dirname "$(dirname "$f")")")
fi
echo "run-1 output: $R1"
[ -f "$R1/outputs/probes/selection_log.csv" ] || { echo "no run-1 probes under $R1"; exit 1; }
[ ! -f "$R1/outputs/probes/FROZEN.json" ] || { echo "run-1 probes are already frozen"; exit 1; }
mkdir -p outputs logs
rm -rf outputs/probes outputs/diagnostics logs/stage34
cp -R "$R1/outputs/probes" "$R1/outputs/diagnostics" outputs/
cp -R "$R1/logs/stage34" logs/
mkdir -p outputs/hidden_states_reports && cp "$R1"/outputs/hidden_states/*.json outputs/hidden_states_reports/
sed "s#^\( *hidden_dir:\).*#\1 $R1/outputs/hidden_states#" config.yaml > /tmp/config_run2.yaml
grep -n "hidden_dir" /tmp/config_run2.yaml

echo "== freeze $(date)"
python scripts/train_probes.py --config /tmp/config_run2.yaml --freeze > logs/stage34/freeze.log
echo "frozen probes: $(grep -c '"probe_' logs/stage34/freeze.log)"
echo "== score (once) $(date)"
python scripts/train_probes.py --config /tmp/config_run2.yaml --score | tee logs/stage34/score.log
python scripts/summarize_test_scores.py /tmp/config_run2.yaml | tee logs/stage34/test_auroc.log
echo "== done $(date)"
