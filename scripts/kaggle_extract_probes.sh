#!/usr/bin/env bash
# Stage 3 + 4 on Kaggle (2x T4), run 1 of 2: hidden states for all 11 sets, then probes on train/val only.
#     bash scripts/kaggle_extract_probes.sh
# Never runs --freeze or --score: look at the diagnostics first, then freeze and score once (run 2).
# Logs: logs/stage34/. Outputs: outputs/hidden_states/*.npz (+ .check.json), outputs/probes/, outputs/diagnostics/.
set -uo pipefail
export HF_HOME=${HF_HOME:-/tmp/hf}
L=logs/stage34; mkdir -p $L

echo "== extract $(date)"
python scripts/extract.py --dataset all --split all --device auto > $L/extract.log 2>&1
rc=$?; grep -E '^\[check\]|^\[warn\]|^failures|Error' $L/extract.log
[ $rc -eq 0 ] || { echo "extract failed (exit $rc)"; tail -n 40 $L/extract.log; exit $rc; }
rm -rf outputs/hidden_states/_shards          # merged .npz files are complete; shards would double the output size
ls -la outputs/hidden_states/

echo "== parity (torch L-BFGS vs sklearn) $(date)"
python scripts/train_probes.py --parity 2>&1 | tee $L/parity.log | tail -n 5

echo "== probe grid (train/val only) $(date)"
python scripts/train_probes.py > $L/train_probes.log 2>&1
rc=$?; tail -n 5 $L/train_probes.log
[ $rc -eq 0 ] || { echo "train_probes failed (exit $rc)"; tail -n 40 $L/train_probes.log; exit $rc; }
python - <<'PY'
import json
for p in json.load(open("outputs/probes/selected.json")):
    print(f"{p['cell']:<55} layer {p['layer']:>2}  C {p['C']:<7g} val AUROC err {p['val_auroc_error']:.3f}  se {p['val_auroc_se']:.3f}  n {p['n_train']}/{p['n_val']}")
PY

echo "== diagnostics $(date)"
for ds in triviaqa nq_open web_questions; do
  for pos in final_token last_answer_token; do
    python scripts/probe_diagnostics.py --dataset $ds --position $pos > $L/diag_${ds}_${pos}.log 2>&1 \
      || echo "diagnostics failed: $ds $pos"
    echo "-- $ds / $pos"; grep -E '^[1-4] |shuffled|probe vs logits|overfit' $L/diag_${ds}_${pos}.log
  done
done
echo "== done $(date)"
