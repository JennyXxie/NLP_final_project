# Stage 3 + 4 results (hidden states, probes, frozen test scores)

Produced on Kaggle from branch `jenny/extract-probes`:
- **Run 1** `notebookb1d5465eff` v3 (2x T4, 5,685 s, `scripts/kaggle_extract_probes.sh`): hidden states for all 11 sets, parity check, probe grid (layer and C chosen on val), diagnostics. No test set read.
- **Run 2** `notebook7c9f2f43a4` v1 (CPU, 60 s, `scripts/kaggle_freeze_score.sh`): `--freeze` (72 probes hashed in `outputs/probes/FROZEN.json`), then `--score` once on all five test sets.

The hidden states (2.5 GB) are not in git; they are the output of Kaggle run 1. Their gate reports are in `outputs/hidden_states_reports/` (all 11 `check.json` ok).

## Checks (train/val only)
- Extraction: 11/11 sets pass (unbatched re-extraction identical, log-prob difference within tolerance), 0 failures, no saved position on `</s>`.
- Parity: our torch L-BFGS vs sklearn on one cell, |ΔAUROC| = 0.00007.
- Diagnostics (`outputs/diagnostics/`, correctness probes): label direction correct, tiny-set overfit reaches 1.0, shuffled-label control 0.46–0.54 (expect 0.5).

Val error AUROC, probe vs log-prob baselines (from the diagnostics, final token):

| Dataset | Probe | −lp_mean | −lp_min | Probe + log-prob |
|---|---|---|---|---|
| TriviaQA | 0.846 | 0.764 | 0.757 | 0.853 |
| NQ-open | 0.798 | 0.711 | 0.705 | 0.791 |
| WebQuestions | 0.796 | 0.652 | 0.655 | 0.799 |

## Frozen test results (error AUROC, correctness probes, matched subset)
Rows are the test sets; each probe was scored once after freezing. The log-prob baselines are computed on exactly the same records. Every probe, label (correct / SE), position and training set is in `outputs/probe_test_auroc.csv`; per-record scores are in `outputs/probe_scores.jsonl`.

| Test set | n | Same-source probe (final / last-answer) | Mixed probe (final / last-answer) | −lp_mean | −lp_min |
|---|---|---|---|---|---|
| triviaqa | 286 | 0.819 / 0.836 | 0.831 / 0.821 | 0.797 | 0.794 |
| nq_open | 270 | 0.785 / 0.784 | 0.740 / 0.761 | 0.698 | 0.718 |
| web_questions | 271 | 0.700 / 0.702 | 0.685 / 0.682 | 0.633 | 0.638 |
| popqa | 431 | — | 0.801 / 0.826 | 0.810 | 0.793 |
| gsm8k | 464 | — | 0.599 / 0.636 | 0.690 | 0.648 |

- In-domain (TriviaQA, NQ-open, WebQuestions test, 300 each before nulls): probes beat both log-prob baselines by 0.02–0.09.
- PopQA (near transfer): probes match the baseline (mixed 0.80/0.83 vs 0.81).
- GSM8K (far transfer, factual-QA probes on math): probes fall below −lp_mean (0.60/0.64 vs 0.69).
- SE-label probes score lower than correctness probes at predicting errors (see the csv), as expected since they were trained on a different target.

## Notes for the paper
- SE probes fit their own two-bin SSE threshold on each training set (train records only); Stage 2's pooled threshold is 0.7475.
- Bootstrap CIs and the remaining baselines are Stage 5 (Seongjun).
