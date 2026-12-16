# SCHEMA.md — data format contract

Everyone codes against this file. **Change it only by team agreement**, and bump the version below when you do.

**Version:** 1.0 · **Model:** `mistralai/Mistral-7B-Instruct-v0.2` (frozen) · **Seed:** 42

## How the files fit together

Each stage writes its **own** files. Nobody edits another stage's output. Records are joined on `id`.

| Stage | Owner | Writes | Reads |
|---|---|---|---|
| 1. Generation | Natalie | `outputs/generations/{dataset}_{split}.jsonl` | `data/splits/` |
| 2. Labeling (judge) | Seongjun | `outputs/labels/{dataset}_{split}.jsonl` | generations |
| 3. Hidden states | Jenny | `outputs/hidden_states/{dataset}_{split}.npz` | generations + labels |

**Splits** live in `data/splits/{dataset}_{split}.json` as a list of `id`s. They are fixed once created.

| Dataset | `dataset` value | Splits |
|---|---|---|
| TriviaQA (`rc.nocontext`) | `triviaqa` | train 1,200 / val 300 |
| Natural Questions open | `nq` | train 1,200 / val 300 |
| WebQuestions | `webq` | train 1,200 / val 300 |
| PopQA | `popqa` | test 500 (held out) |
| GSM8K (`main`) | `gsm8k` | test 500 (held out) |

## Merged record (one per question)

The record below is what you get after joining all three stages. Fields are marked with the stage that writes them.

| Field | Type | Stage | Meaning |
|---|---|---|---|
| `id` | str | 1 | Unique across all datasets, e.g. `"triviaqa_00042"` |
| `dataset` | str | 1 | One of the `dataset` values above |
| `split` | str | 1 | `"train"`, `"val"`, or `"test"` |
| `question` | str | 1 | Raw question text |
| `gold_answers` | list[str] | 1 | All accepted answers and aliases. GSM8K: one numeric string |
| `prompt_token_ids` | list[int] | 1 | Exact token IDs fed to the model, including chat-template special tokens |
| `greedy_response` | str | 1 | Decoded greedy answer |
| `greedy_token_ids` | list[int] | 1 | Generated token IDs, **excluding** the final EOS token |
| `greedy_token_logprobs` | list[float] | 1 | Log-probability of each token in `greedy_token_ids` (same length) |
| `samples` | list[{text, total_logprob}] | 1 | Exactly 10 answers sampled at temperature 1.0 |
| `gen_config` | dict | 1 | Prompt template name, `max_new_tokens`, temperature, seed |
| `answer_span` | [int, int] or null | 2 | Exact answer location in `greedy_token_ids` (see conventions) |
| `extracted_answer` | str or null | 2 | The exact answer text the span points to, e.g. `"Canberra"` |
| `correct` | 0, 1, or null | 2 | Is the greedy answer correct? |
| `correct_method` | str | 2 | `"string_match"` or `"judge"` (which one decided `correct`) |
| `cluster_ids` | list[int] | 2 | Meaning-group ID for each of the 10 samples (same length as `samples`) |
| `semantic_entropy` | float | 2 | Entropy over the meaning groups in `cluster_ids` |
| `se_label` | `"high"`, `"low"`, or null | 2 | `semantic_entropy` split at the threshold below |
| `failure` | str or null | 2 | Why a field is null, e.g. `"span_not_found"`, `"judge_unparseable"` |

**Meaning of `correct`:** `1` means the greedy answer is correct. The probes predict **errors**, so the probe target is `1 - correct`. Keep `correct` itself as defined here, so baselines and probes never disagree about the sign.

## Conventions (where bugs hide)

**Token positions.** `answer_span = [start, end)` is a 0-based span with an **exclusive** end, indexing into `greedy_token_ids` (response tokens only, not the prompt). To find a token's position in the full sequence `prompt_token_ids + greedy_token_ids`, add `P = len(prompt_token_ids)`.

The three probe positions, as indices into the full sequence:

| Position name | Index | Meaning |
|---|---|---|
| `end_of_question` | `P - 1` | Last prompt token, before the model answers |
| `final_token` | `P + len(greedy_token_ids) - 1` | Last generated token (EOS excluded) |
| `last_answer_token` | `P + answer_span[1] - 1` | Last token of the exact answer |

**Hidden states must use the saved token IDs.** Feed `prompt_token_ids + greedy_token_ids` to the model directly. **Never re-tokenize the text**: it can shift positions without any error.

**GSM8K.** The exact answer is the final number in "The answer is N." `correct` compares numbers (so `42` = `42.0`), and `cluster_ids` groups samples by their final number, with no judge model.

**Semantic-entropy threshold.** The high/low cutoff is fit on **training-split records only**, using the method from Kossen et al. (the split that minimizes within-group squared error). The same cutoff is then applied to val and test. Save it in `outputs/labels/se_threshold.json`.

**Nulls.** Use `null` (never `-1` or `""`) when a value can't be computed, and always fill in `failure` with the reason. Every stage keeps null records in its files rather than dropping them, so failure counts can be reported for each condition.

## Hidden-states file (`.npz`, stage 3)

| Array | Shape | Notes |
|---|---|---|
| `ids` | `[N]` | Row order: row `i` belongs to `ids[i]` |
| `layers` | `[L]` | Which layers were saved, e.g. every 4th: `[0, 4, ..., 32]` |
| `end_of_question` | `[N, L, 4096]` | float16 |
| `final_token` | `[N, L, 4096]` | float16 |
| `last_answer_token` | `[N, L, 4096]` | float16; rows are all-zero where `answer_span` is null (check `failure`) |

## Checks every stage runs on its own output

- Record count matches `data/splits/`, and no `id` appears twice.
- List lengths match: `greedy_token_ids` and `greedy_token_logprobs`; `samples` and `cluster_ids`; `samples` is always 10 long.
- Spans are valid: `0 <= start < end <= len(greedy_token_ids)`, and decoding the span gives back `extracted_answer`.
- No `id` from a `test` split appears in anything used to train a probe or fit the threshold.
