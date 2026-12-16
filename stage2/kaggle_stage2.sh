#!/usr/bin/env bash
# Stage 2 labels for every generation file on Kaggle (2x T4). Run from the repo root:
#     bash stage2/kaggle_stage2.sh
# 1) Mistral via vLLM, loaded once: smoke test on the 50 pilot questions (stops if correctness
#    agreement < 0.9), then answer extraction + correctness, then sampled-answer extraction
# 2) token spans (join), DeBERTa clustering (microsoft/deberta-large-mnli, as in the pilot), GSM8K numeric path
# 3) finalize: one SE threshold fitted on the 3 train files, labels for all files -> outputs/labels/
# Every step resumes or skips finished files, so the script can simply be rerun. Logs: logs/stage2/.
# Generation files are only read, never written.
set -uo pipefail
export HF_HOME=${HF_HOME:-/tmp/hf}
G=outputs/generations; W=outputs/work; L=logs/stage2; TOK=mistralai/Mistral-7B-Instruct-v0.2
mkdir -p $L $W/base_labels $W/entropy $W/review
stems=$(ls $G/*.jsonl | xargs -n1 basename | sed 's/\.jsonl$//' | grep -v '^gsm8k_')

echo "== mistral phases $(date)"
python stage2/run_stage2.py --phases smoke judge samples --tp 2 > $L/mistral.log 2>&1
rc=$?; grep -E '^\[smoke\]|differs|^\[judge\]|^\[samples\]|round|done' $L/mistral.log | tail -n 40
[ $rc -eq 0 ] || { echo "mistral phases failed (exit $rc), see $L/mistral.log"; exit $rc; }

echo "== join + cluster $(date)"
for s in $stems; do
  [ -s $W/base_labels/$s.jsonl ] || python stage2/judge_pipeline_v1_1.py join --generated $G/$s.jsonl \
      --extracted $W/prompts/$s/${s}_extraction.jsonl --correctness $W/prompts/$s/${s}_correctness.jsonl \
      --tokenizer $TOK --strict-schema --output $W/base_labels/$s.jsonl >> $L/join.log 2>&1 || echo "join failed: $s"
  [ -s $W/entropy/$s.jsonl ] || python stage2/sample_semantic_v2_1.py cluster --input $W/sample_answers/$s.jsonl \
      --out $W/entropy/$s.jsonl --review $W/review/$s.csv --nli-model microsoft/deberta-large-mnli \
      >> $L/cluster.log 2>&1 || echo "cluster failed: $s"
done
tail -n 3 $L/join.log $L/cluster.log

echo "== gsm8k numeric $(date)"
: > $W/empty.jsonl
[ -s $W/base_labels/gsm8k_test.jsonl ] || python stage2/judge_pipeline_v1_1.py join --generated $G/gsm8k_test.jsonl \
    --extracted $W/empty.jsonl --correctness $W/empty.jsonl --tokenizer $TOK --strict-schema \
    --output $W/base_labels/gsm8k_test.jsonl > $L/gsm8k.log 2>&1
[ -s $W/entropy/gsm8k_test.jsonl ] || python stage2/judge_pipeline_v1_1.py entropy --generated $G/gsm8k_test.jsonl \
    --engine exact --strict-schema --output $W/entropy/gsm8k_test.jsonl >> $L/gsm8k.log 2>&1
tail -n 3 $L/gsm8k.log

echo "== finalize $(date)"
python stage2/full_dataset_readiness.py finalize --generations-dir $G --base-labels-dir $W/base_labels \
    --entropy-dir $W/entropy --output-dir outputs/labels --full 2>&1 | tee $L/finalize.log
for g in $G/*.jsonl; do s=$(basename $g .jsonl)
  python stage2/full_dataset_readiness.py audit --generated $g --labels outputs/labels/$s.jsonl --full \
      --split-ids data/splits/$s.json --tokenizer $TOK --report $L/audit_$s.json > /dev/null 2>&1
  echo "audit $s: exit $?"
done
echo "== done $(date)"
