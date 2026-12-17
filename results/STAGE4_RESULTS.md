# Stage 3 + 4 results (hidden states, probes, frozen test scores)

Produced on Kaggle from the stage 3/4 code (now on `main`):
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

With bootstrap 95% CIs and paired tests (`results/BOOTSTRAP.md`, 2,000 resamples, Kaggle `notebook7c9f2f43a4` v2):
- **In-domain:** probes are above both log-prob baselines on all three test sets (+0.02 to +0.09), but the gain is significant only on **NQ-open** (same-source probe +0.087 vs −lp_mean, 95% CI [+0.020, +0.151], p = 0.003; +0.067 vs −lp_min, p = 0.016). On TriviaQA (+0.02 to +0.04) and WebQuestions (+0.05 to +0.07) the CIs include 0.
- **Semantic entropy** as a detector: probes are above it in-domain (+0.00 to +0.08), none significant. SE needs 10 samples per question; the probe needs one forward pass.
- **PopQA (near):** probes equal the baselines (differences −0.01 to +0.03, all p > 0.15).
- **GSM8K (far):** the final-token mixed probe is significantly worse than −lp_mean (−0.092, p = 0.004), and probes are far worse than SE (0.795; −0.16 to −0.20, p = 0.001). Factual-QA probes do not transfer to math.
- p-values are uncorrected for the number of comparisons.
- SE-label probes score lower than correctness probes at predicting errors (see the csv), as expected since they were trained on a different target.

## Notes for the paper
- SE probes fit their own two-bin SSE threshold on each training set (train records only); Stage 2's pooled threshold is 0.7475.
