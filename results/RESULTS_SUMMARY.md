# Results summary: generation → labeling → extraction → probes → bootstrap

This document summarizes every experiment in the project's final pipeline, in the order it was run. Jenny ran all of these experiments on her Kaggle account and committed the results to this repository. Seongjun Park wrote the stage-2 labeling scripts, which Jenny adapted and ran on the full data. Natalie McKenzie generated the 900 in-domain test questions.

**Model.** Mistral-7B-Instruct-v0.2 (revision `63a8b081…`, float16) is both the model under study and the correctness judge. `microsoft/deberta-large-mnli` clusters sampled answers for semantic entropy.

**Takeaway.** Hidden-state probes beat log-probability baselines on all three in-domain test sets, but the gain is significant only on NQ-open. They match semantic entropy at a tenth of the inference cost, are on par with the baselines on PopQA (near transfer), and do not transfer to math (GSM8K, far transfer).

---

## 1. Generation

Jenny generated answers for all 5,500 train, val and transfer-test questions on Kaggle (2× T4, 28,471 s ≈ 7.9 h, notebook `notebookc5574483c1`). Each question has one greedy answer (Hugging Face transformers, batch size 1) and 10 sampled answers (vLLM, temperature 1). Natalie generated the 900 in-domain test questions the same way.

| Set | Questions | Role |
|---|---|---|
| TriviaQA, NQ-open, WebQuestions | 1,200 train + 300 val each | probe training and selection |
| TriviaQA, NQ-open, WebQuestions | 300 test each (Natalie) | in-domain test |
| PopQA | 500 | near-transfer test |
| GSM8K | 500 | far-transfer test |

- **Token caps (TA comment #4).** Jenny raised the caps from 48 to 256 tokens for factual questions and 1,024 for math. At the new caps 0–1 answers per factual file and 3 of 500 GSM8K answers were truncated.
- **No leakage.** The 900 in-domain test questions share no IDs and no question text with train or val.
- **Stop rule.** Generation stops only at end-of-sequence. The trailing `</s>` is kept in the files and dropped when they are read.

## 2. Labeling

Jenny adapted Seongjun's labeling scripts to the full files: repository dataset names, the trailing `</s>`, the split format, and a batched vLLM backend for the judge. She ran them on Kaggle (2× T4) in two runs: 6,601 s for the 8 original files and 1,659 s for the 900 in-domain test questions (notebook `notebookb1d5465eff`, versions 1–2).

- **Correctness.** Mistral first extracts the answer from the response, then judges it against the gold answers. GSM8K is judged by comparing the numeric answer.
- **Semantic entropy (SE).** DeBERTa-large-MNLI clusters the 10 sampled answers; GSM8K samples are clustered by numeric value.
- **High/low SE cut-off.** 0.7475, fitted by two-bin SSE on the 3 train files only.
- **Smoke test.** Before the full run, the judge was rerun on the 50 pilot questions. It agreed with the pilot labels on 47 of 49 comparable questions (0.959). Both disagreements had the same extracted answer, likely float16 vs the pilot's 4-bit judge.
- **GSM8K fixes.** Jenny fixed the answer parser, which missed answers like "The answer is $44.". She also made samples without a number form one shared no-answer cluster, the rule the factual path already used. Empty GSM8K labels fell from 161 to 36 (correctness) and from 380 to 0 (SE). Seongjun has been asked to review this change.
- **Checks.** All 11 label files pass Seongjun's readiness audit with exit code 0, including token-level span checks.

| Set | n | Correct / wrong / no label | High SE / low SE / no label |
|---|---|---|---|
| TriviaQA train | 1,200 | 805 / 349 / 46 | 220 / 823 / 157 |
| NQ-open train | 1,200 | 509 / 591 / 100 | 451 / 454 / 295 |
| WebQuestions train | 1,200 | 671 / 415 / 114 | 365 / 588 / 247 |
| TriviaQA val | 300 | 185 / 103 / 12 | 57 / 206 / 37 |
| NQ-open val | 300 | 140 / 133 / 27 | 110 / 123 / 67 |
| WebQuestions val | 300 | 173 / 102 / 25 | 81 / 158 / 61 |
| TriviaQA test | 300 | 186 / 100 / 14 | 60 / 213 / 27 |
| NQ-open test | 300 | 122 / 149 / 29 | 107 / 121 / 72 |
| WebQuestions test | 300 | 169 / 102 / 29 | 111 / 133 / 56 |
| PopQA test | 500 | 111 / 320 / 69 | 199 / 198 / 103 |
| GSM8K test | 500 | 246 / 218 / 36 | 353 / 147 / 0 |

Files: `outputs/labels/`, `outputs/labels/se_threshold.json`.

## 3. Hidden-state extraction

Jenny extracted hidden states for all 11 sets on Kaggle (2× T4, 17 min, notebook `notebookb1d5465eff` v3). One forward pass over prompt + greedy answer saves 17 layers (0, 2, …, 32) at three positions: the end of the question, the final answer token (`</s>` excluded) and the last token of the extracted answer span.

- **Gate checks.** 11 of 11 sets pass. Unbatched re-extraction matches, and the recomputed answer log-probabilities match the saved ones within tolerance. There were 0 failures, and no saved position lands on `</s>`.
- **Storage.** The hidden states (2.5 GB) stay on Kaggle as the notebook output. Their check reports are in `outputs/hidden_states_reports/`.

## 4. Probes

Jenny trained L2-regularized logistic-regression probes with her own full-batch L-BFGS loop (torch), with sklearn as the reference. Layer and C were chosen on val only; no test file was read until the probes were frozen.

- **Grid.** 72 probes: label (correctness, SE) × position variant (final token, last answer token, end of question, plus final token on all records) × training set (TriviaQA, NQ-open, WebQuestions, mixed, and 5 more random mixed draws to measure variance).
- **Parity.** Jenny's trainer matches sklearn: |ΔAUROC| = 0.00007.
- **Selected layers.** Mostly 14–18, the middle of the network.

**Training evidence (TA comment #1).** All numbers are val error AUROC, correctness probe, final token, from `outputs/diagnostics/`:

| Dataset | Probe | −lp_mean | −lp_min | Probe + log-prob | Shuffled-label control |
|---|---|---|---|---|---|
| TriviaQA | 0.846 | 0.764 | 0.757 | 0.853 | 0.538 ± 0.089 |
| NQ-open | 0.798 | 0.711 | 0.705 | 0.791 | 0.494 ± 0.037 |
| WebQuestions | 0.796 | 0.652 | 0.655 | 0.799 | 0.498 ± 0.050 |

- **Bug checks.** Label direction is correct (target = error), saved positions decode to real answer tokens, and a weakly regularized probe fits a 20-example set perfectly.
- **Shuffled-label control.** Retraining on permuted train labels gives about 0.5, so the probes learn real signal rather than noise.
- **Figures.** Per-dataset C sweeps (train vs val), layer sweeps and learning curves (100 to 1,200 examples) are in `outputs/diagnostics/`.

## 5. Frozen test scores

Jenny froze all 72 probes by SHA-256 hash and then scored every test set exactly once (Kaggle CPU, notebook `notebook7c9f2f43a4` v1). The table shows error AUROC for correctness probes on the records with an answer span. Baselines are computed on the same records.

| Test set | n (errors) | Same-source probe (final / last answer) | Mixed probe (final / last answer) | −lp_mean | −lp_min | Semantic entropy* |
|---|---|---|---|---|---|---|
| TriviaQA | 286 (100) | 0.819 / 0.836 | 0.831 / 0.821 | 0.797 | 0.794 | 0.791 |
| NQ-open | 270 (148) | 0.785 / 0.784 | 0.740 / 0.761 | 0.698 | 0.718 | 0.765 |
| WebQuestions | 271 (102) | 0.700 / 0.702 | 0.685 / 0.682 | 0.633 | 0.638 | 0.630 |
| PopQA | 431 (320) | — | 0.801 / 0.826 | 0.810 | 0.793 | 0.812 |
| GSM8K | 464 (218) | — | 0.599 / 0.636 | 0.690 | 0.648 | 0.795 |

\*Semantic entropy is scored on the records that have it: 266, 215, 230, 351 and 464.

All 160 probe × test-set results, including the SE-label probes, are in `outputs/probe_test_auroc.csv`; per-question scores are in `outputs/probe_scores.jsonl`.

## 6. Bootstrap confidence intervals and paired tests

Jenny computed percentile-bootstrap 95% confidence intervals and paired tests for every probe against each baseline. She used 2,000 resamples of the test records (seed 0), drawing the same resampled records for probe and baseline, with two-sided p-values. The run was on Kaggle CPU (notebook `notebook7c9f2f43a4` v2, 578 s) and reproduced byte-identically on a laptop.

| Test set | Probe | AUROC [95% CI] | Δ vs −lp_mean [95% CI], p | Δ vs SE [95% CI], p |
|---|---|---|---|---|
| TriviaQA | TriviaQA, last answer | 0.836 [0.783, 0.881] | +0.038 [−0.016, +0.095], 0.170 | +0.047 [−0.011, +0.105], 0.118 |
| NQ-open | NQ-open, final | 0.785 [0.730, 0.836] | **+0.087 [+0.020, +0.151], 0.003** | +0.042 [−0.029, +0.111], 0.215 |
| NQ-open | NQ-open, last answer | 0.784 [0.729, 0.836] | **+0.086 [+0.015, +0.158], 0.014** | +0.047 [−0.018, +0.115], 0.158 |
| WebQuestions | WebQuestions, last answer | 0.702 [0.638, 0.767] | +0.069 [−0.014, +0.148], 0.102 | +0.078 [−0.007, +0.161], 0.076 |
| PopQA | mixed, last answer | 0.826 [0.780, 0.870] | +0.016 [−0.029, +0.061], 0.515 | +0.001 [−0.042, +0.046], 0.976 |
| GSM8K | mixed, final | 0.599 [0.548, 0.648] | **−0.092 [−0.157, −0.027], 0.004** | **−0.196 [−0.253, −0.134], 0.001** |
| GSM8K | mixed, last answer | 0.636 [0.587, 0.685] | −0.055 [−0.112, +0.006], 0.081 | **−0.159 [−0.219, −0.096], 0.001** |

Bold rows are significant at 0.05.

- **In-domain.** Probes are above both log-prob baselines on all three test sets (+0.02 to +0.09). The gain is significant only on NQ-open, where it is also significant against −lp_min (+0.067, p = 0.016). On TriviaQA and WebQuestions the confidence intervals include 0.
- **Against semantic entropy.** Probes are +0.00 to +0.08 higher in-domain, none significant. Probes need one forward pass, while semantic entropy needs 10 samples plus clustering.
- **PopQA.** On par with every baseline (all p > 0.15).
- **GSM8K.** Factual-QA probes are worse than −lp_mean, significantly so for the final-token probe, and far worse than semantic entropy.
- **Multiple comparisons.** p-values are not corrected for the number of comparisons, so treat individual p-values near 0.05 with caution.

Full results: `results/BOOTSTRAP.md` (main probes) and `results/bootstrap_ci.csv` (all 160 rows).

## 7. Notes for the paper

- **Clustering model.** It is `microsoft/deberta-large-mnli`; the milestone report names `deberta-v2-xlarge-mnli`.
- **Judge precision.** The judge ran in float16 via vLLM; the pilot used a 4-bit Hugging Face model.
- **SE cut-off.** The SE probes fit their own two-bin SSE cut-off on each training set (train records only); the stage-2 labels use the pooled 0.7475.
- **Leading space in samples.** Samples generated with vLLM start with a space; the in-domain test samples (Hugging Face) do not. Clustering strips spaces before comparing, so only the extraction prompts for long samples differ.
- **Selection used val.** Val was used for layer and C selection; the in-domain test sets were scored once, after freezing.

## Reproducibility

| Stage | Script | Kaggle run |
|---|---|---|
| Generation | `scripts/kaggle_full_run.sh` | `notebookc5574483c1` |
| Labeling | `stage2/kaggle_stage2.sh`, `stage2/kaggle_stage2_indomain.sh` | `notebookb1d5465eff` v1–v2 |
| Extraction + probes + diagnostics | `scripts/kaggle_extract_probes.sh` | `notebookb1d5465eff` v3 |
| Freeze + score | `scripts/kaggle_freeze_score.sh` | `notebook7c9f2f43a4` v1 |
| Bootstrap | `scripts/kaggle_bootstrap.sh` | `notebook7c9f2f43a4` v2 |
