#!/usr/bin/env bash
# Full generation on Kaggle (2x T4, 16 GB each). Run from the repo root:  bash scripts/kaggle_full_run.sh
# 1) greedy (HF, batch 1) on both GPUs in parallel, split by dataset
# 2) vLLM check, then sampling with tensor parallel over both GPUs (HF on both GPUs if vLLM fails)
# 3) merge + output checks. Logs: logs/*.log. Every phase resumes from outputs/generations/_partial.
set -uo pipefail
mkdir -p logs
export HF_HOME=${HF_HOME:-/tmp/hf}

# T4 settings: only speed/memory, not what is generated (see config.yaml comments)
sed -i 's/^    gpu_memory_utilization: .*/    gpu_memory_utilization: 0.90/' config.yaml
sed -i 's/^    enforce_eager: .*/    enforce_eager: true/' config.yaml
grep -q "tensor_parallel_size" config.yaml || sed -i 's/^    batch_questions: \(.*\)/    batch_questions: \1\n    tensor_parallel_size: 2/' config.yaml

echo "== greedy $(date)"
python -c "from huggingface_hub import snapshot_download as s; import yaml; m=yaml.safe_load(open('config.yaml'))['model']; s(m['name'], revision=m['revision'])"
( for ds in gsm8k popqa; do CUDA_VISIBLE_DEVICES=0 python scripts/generate.py --dataset $ds --split all --phase greedy; done ) > logs/greedy_gpu0.log 2>&1 &
( for ds in triviaqa nq_open web_questions; do CUDA_VISIBLE_DEVICES=1 python scripts/generate.py --dataset $ds --split all --phase greedy; done ) > logs/greedy_gpu1.log 2>&1 &
wait
tail -n 3 logs/greedy_gpu0.log logs/greedy_gpu1.log

echo "== sampling $(date)"
if python scripts/check_vllm.py > logs/check_vllm.log 2>&1; then
  tail -n 2 logs/check_vllm.log
  python scripts/generate.py --dataset all --split all --phase sample > logs/sample_vllm.log 2>&1
else
  tail -n 15 logs/check_vllm.log
  echo "vLLM check failed -> HF sampling on both GPUs"
  sed -i 's/^    backend: auto .*/    backend: hf/' config.yaml
  ( for ds in gsm8k popqa; do CUDA_VISIBLE_DEVICES=0 python scripts/generate.py --dataset $ds --split all --phase sample; done ) > logs/sample_gpu0.log 2>&1 &
  ( for ds in triviaqa nq_open web_questions; do CUDA_VISIBLE_DEVICES=1 python scripts/generate.py --dataset $ds --split all --phase sample; done ) > logs/sample_gpu1.log 2>&1 &
  wait
fi

echo "== merge $(date)"
python scripts/generate.py --dataset all --split all --phase merge 2>&1 | tee logs/merge.log
python -m pytest -q tests/test_outputs.py 2>&1 | tail -n 5
echo "== done $(date)"
