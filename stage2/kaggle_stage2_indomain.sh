#!/usr/bin/env bash
# Stage 2 labels for the 900 in-domain test questions only (triviaqa/nq_open/web_questions _test), Kaggle 2x T4.
#     bash stage2/kaggle_stage2_indomain.sh
# Same judge, prompts and DeBERTa clustering as stage2/kaggle_stage2.sh, but no smoke test and no finalize:
# the SE threshold is fitted on the train files only, so finalize is rerun locally with the existing train
# outputs and gives the same threshold. Output: outputs/work/{base_labels,entropy,review}/*_test.*
set -uo pipefail
export HF_HOME=${HF_HOME:-/tmp/hf}
G=outputs/generations; W=outputs/work; L=logs/stage2; TOK=mistralai/Mistral-7B-Instruct-v0.2
stems="triviaqa_test nq_open_test web_questions_test"
mkdir -p $L $W/base_labels $W/entropy $W/review

echo "== mistral phases $(date)"
python stage2/run_stage2.py --phases judge samples --tp 2 --only $stems > $L/mistral_indomain.log 2>&1
rc=$?; grep -E '^\[judge\]|^\[samples\]|round|done' $L/mistral_indomain.log | tail -n 20
[ $rc -eq 0 ] || { echo "mistral phases failed (exit $rc), see $L/mistral_indomain.log"; tail -n 30 $L/mistral_indomain.log; exit $rc; }

echo "== join + cluster $(date)"
for s in $stems; do
  [ -s $W/base_labels/$s.jsonl ] || python stage2/judge_pipeline_v1_1.py join --generated $G/$s.jsonl \
      --extracted $W/prompts/$s/${s}_extraction.jsonl --correctness $W/prompts/$s/${s}_correctness.jsonl \
      --tokenizer $TOK --strict-schema --output $W/base_labels/$s.jsonl >> $L/join_indomain.log 2>&1 || echo "join failed: $s"
  [ -s $W/entropy/$s.jsonl ] || python stage2/sample_semantic_v2_1.py cluster --input $W/sample_answers/$s.jsonl \
      --out $W/entropy/$s.jsonl --review $W/review/$s.csv --nli-model microsoft/deberta-large-mnli \
      >> $L/cluster_indomain.log 2>&1 || echo "cluster failed: $s"
  echo "$s: base $(wc -l < $W/base_labels/$s.jsonl 2>/dev/null) entropy $(wc -l < $W/entropy/$s.jsonl 2>/dev/null)"
done
tail -n 3 $L/join_indomain.log $L/cluster_indomain.log
echo "== done $(date)"
