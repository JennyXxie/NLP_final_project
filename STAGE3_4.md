# Stages 3–4: hidden states and probes (Jenny)

```
halugen/extract.py       stage 3: teacher-forced forward pass, 3 positions x 17 layers, sharded + resumable
halugen/probes.py        stage 4: SE threshold, null rule, logistic-regression grid, freeze, test scoring
scripts/extract.py       CLI for stage 3 (GPU)   - also runs the stage-3 gate checks
scripts/train_probes.py  CLI for stage 4 (CPU)   - train / --freeze / --score / --parity
colab_extract_probe.ipynb  thin Colab driver
tests/test_extract.py    tiny random Mistral on CPU: padding, offsets, EOS handling, resume, gate checks
tests/test_probes.py     synthetic features with a planted signal: selection, matched subsets, freeze, tamper check
```

## What stage 3 reads

| file | from | fields used |
|---|---|---|
| `outputs/generations/{ds}_{split}.jsonl` | stage 1 | `id`, `prompt_token_ids`, `greedy_token_ids`, `greedy_token_logprobs` |
| `outputs/labels/{ds}_{split}.jsonl` | stage 2 | `id`, `answer_span` (optional; without it `last_answer_token` is all zero) |

**Trailing `</s>`.** Stage 1 keeps the EOS in `greedy_token_ids`. Stage 3 drops it before the forward pass.
Attention is causal, so no other hidden state changes, and `final_token` is the last content token (the state
that predicts `</s>`). **No regeneration is needed.** Stage 2 spans already index `greedy_token_ids` and never
cover the EOS, and stage 3 asserts both.

## What stage 3 writes: `outputs/hidden_states/{ds}_{split}.npz`

| key | shape | meaning |
|---|---|---|
| `ids` | [N] | record ids, generation-file order |
| `layers` | [17] | `hidden_states` index: 0 = embeddings, l = after block l, 32 = after the final norm |
| `end_of_question`, `final_token`, `last_answer_token` | [N, 17, 4096] fp16 | P−1, P+G−1, P+span_end−1 |
| `valid_<position>` | [N] bool | False ⇔ row is zero (null span / empty response) |
| `answer_span` | [N, 2] | spans used (−1 = null). A resume with different spans is refused |
| `lp_max_abs_diff` | [N] | teacher-forced vs. saved greedy logprobs (offset check, every record) |

Gate checks are written to `{ds}_{split}.check.json`: unbatched re-extraction of 5 records, logprob match, and zero rows exactly where the span is null.

## Stage 4

* **Cells:** label {correct, se} × train set {triviaqa, nq_open, web_questions, mixed} × (position, subset)
  {final_token/matched, last_answer_token/matched, final_token/all, end_of_question/matched}, so 32 probes,
  16 of them in the main grid (the matched ones at the two main positions). Five extra mixed redraws (`mixed_s1..5`) cover the variance check.
* **Null rule (one rule everywhere):** `correct` and `semantic_entropy` must both be non-null. `matched` also needs a span.
  Correctness and SE cells therefore train on identical records.
* **SE threshold:** fit inside each cell on its own train records (SSE split, Kossen et al.), never global.
  `se_label` from stage 2 is ignored. `--se-threshold median` gives the sensitivity row.
* **Selection:** layer × C on the val **error** AUROC for both labels. `--select-on se` gives the no-gold variant.
* **Leakage guards:** training refuses any split but train/val. Test scoring refuses until `--freeze`
  has hashed every probe, and a probe edited after freezing is rejected.
* **Outputs:** `probe_{label}_{trainset}_{position}_{subset}.pkl` (plain arrays: mean, scale, coef, intercept,
  layer, C, threshold, val AUROCs, train ids), `selection_log.csv` (every layer × C row → layer-curve figure),
  `selected.json`, `FROZEN.json`, then `outputs/probe_scores.jsonl` with rows `id, test_set, method, score, error`
  for the stage-5 scores table. `method = probe|{label}|{trainset}|{position}|{subset}`. A probe writes no row where its
  position is missing, so intersect ids before a paired comparison.
* **Own training loop:** `TorchLogReg` (L2, full-batch LBFGS, same objective as sklearn `class_weight="balanced"`) is the default backend; sklearn is the reference.
  `--parity` checks it against sklearn on one real cell (target |ΔAUROC| < 0.005).
