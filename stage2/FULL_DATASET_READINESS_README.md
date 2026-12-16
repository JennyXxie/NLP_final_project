# Full-dataset readiness audit (SCHEMA v1.0)

This package **does not** contain Natalie's full data, and **does not** run Mistral or DeBERTa in advance. It validates available data and provides the same-labeling method for full datasets. Files are never silently rewritten. It was unit-tested using small *synthetic* JSONL records, not the user's real 50-question Colab run.

## Files

- `full_dataset_readiness.py`: CPU-only generation/labels/samples/entropy audit + full train-only threshold fit / label export.
- `sample_semantic_v2_1.py`: backward-compatible version of sample extraction + DeBERTa clustering. `extract --resume` now checks that the existing question and **all 10 original samples** match current inputs before reusing records. Use `extract` and `cluster`; its `threshold` remains *pilot only*.
- `judge_pipeline_v1_1.py`: existing SCHEMA-aligned judge pipeline, with a minor GSM8K correction: when numeric sample parsing fails, output `cluster_ids` remains length 10 while entropy is null and `failure` is set.
- `judge_prompt_runner_v3.py`: existing local-Mistral greedy extraction and correctness runner.
- `SCHEMA.md`: team's version 1.0 contract. It must not be edited without team agreement.

## A. Check the current 50-question pilot in Colab (no GPU needed)

Upload `full_dataset_readiness.py` to `/content/`. Run:

```python
!python /content/full_dataset_readiness.py audit \
  --generated /content/triviaqa_train.jsonl \
  --samples /content/sample_answers_v2_reviewed3.jsonl \
  --entropy /content/semantic_entropy_v2_verified4.jsonl \
  --report /content/readiness_pilot.json
```

**Expected important finding**: many existing pilot generation records end with EOS token ID `2`. This violates the team's token-ID contract. **Do not edit Natalie's original generation file yourself**. Agree on the corrected file with Natalie and Jenny. `ready_under_schema=false` is expected while EOS remains.

Do **not** include `--labels /content/outputs/labels_pilot/v5/...` together with `--entropy ...verified4...`: v5 labels were generated before the verified4 modifications and will legitimately mismatch. Use a matching pair when you audit both.

For a detailed span verification, supply `--tokenizer mistralai/Mistral-7B-Instruct-v0.2` (requires transformers and access to the tokenizer). The strict schema says decoded saved token IDs must equal `extracted_answer`; boundary whitespace can cause legitimate alignment ambiguity. Do not silently re-tokenize to resolve this.

## B. Source data requirements before a full run

The team contract requires exactly eight files in `outputs/generations/`:

- `triviaqa_train.jsonl` (1200), `triviaqa_val.jsonl` (300)
- `nq_open_train.jsonl` (1200), `nq_open_val.jsonl` (300)
- `web_questions_train.jsonl` (1200), `web_questions_val.jsonl` (300)
- `popqa_test.jsonl` (500), `gsm8k_test.jsonl` (500)

For each file run the *read-only* preflight:

```python
from pathlib import Path
import subprocess

for gen in sorted(Path('/content/outputs/generations').glob('*.jsonl')):
    subprocess.run([
        'python', '/content/full_dataset_readiness.py', 'audit',
        '--generated', str(gen), '--full',
        '--report', f'/content/outputs/work/{gen.stem}_readiness.json',
    ], check=True)
```

The preflight will stop on a missing field, duplicate ID, invalid sample list, or final EOS token. Also verify the fixed split-ID lists in `data/splits/` using `--split-ids /content/data/splits/triviaqa_train.json` on an individual file.

## C. Run the stages for non-GSM8K splits

This uses a single consistent fixed model/algorithm instead of manually editing labels. On a GPU Colab, upload the scripts to `/content/` and run once per input split, changing only `stem` (e.g. `triviaqa_train`, `triviaqa_val`, `nq_open_train`, ...). Use separate input/output directories so no stage modifies another's files.

```python
import subprocess
from pathlib import Path

stem = 'triviaqa_train'  # repeat programmatically over the seven non-GSM8K files
G = Path('/content/outputs/generations') / f'{stem}.jsonl'
W = Path('/content/outputs/work')
for d in ['prompts', 'sample_answers', 'entropy', 'base_labels', 'review']:
    (W / d).mkdir(parents=True, exist_ok=True)

subprocess.run(['python', '/content/judge_prompt_runner_v3.py',
  '--generated', str(G), '--outdir', str(W/'prompts'/stem),
  '--backend', 'local', '--limit', '0', '--resume'], check=True)

subprocess.run(['python', '/content/judge_pipeline_v1_1.py','join',
  '--generated',str(G),
  '--extracted',str(W/'prompts'/stem/f'{stem}_extraction.jsonl'),
  '--correctness',str(W/'prompts'/stem/f'{stem}_correctness.jsonl'),
  '--tokenizer','mistralai/Mistral-7B-Instruct-v0.2',
  '--strict-schema',
  '--output',str(W/'base_labels'/f'{stem}.jsonl')],check=True)

subprocess.run(['python', '/content/sample_semantic_v2_1.py','extract',
  '--generated',str(G),'--runner','/content/judge_prompt_runner_v3.py',
  '--out',str(W/'sample_answers'/f'{stem}.jsonl'),'--resume'],check=True)

subprocess.run(['python', '/content/sample_semantic_v2_1.py','cluster',
  '--input',str(W/'sample_answers'/f'{stem}.jsonl'),
  '--out',str(W/'entropy'/f'{stem}.jsonl'),
  '--review',str(W/'review'/f'{stem}.csv')],check=True)
```

The `join` command's strict span check may flag some answer spans as null when the saved tokenizer IDs decode with extra boundary whitespace. This is a **team-level SCHEMA decision**, not something to silently repair.

Note: these calls process the entire split when run without `--limit`; don't launch the GPU-heavy batch before source files and experimental choices are finalized. The two Mistral tasks run as separate processes; scripts will reload weights.

## D. GSM8K is a separate numeric pathway

According to the team schema, GSM8K matches and clusters **final numbers from `The answer is N.`**, not NLI equivalence. Do not run generic sample-answer Mistral extraction for GSM8K. The `judge_pipeline_v1_1.py` code supports the numeric pathway. Example:

```python
from pathlib import Path
import subprocess
W=Path('/content/outputs/work'); G='/content/outputs/generations/gsm8k_test.jsonl'
empty=W/'empty.jsonl'; empty.parent.mkdir(parents=True,exist_ok=True); empty.write_text('')
subprocess.run(['python','/content/judge_pipeline_v1_1.py','join',
 '--generated',G,'--extracted',str(empty),'--correctness',str(empty),
 '--tokenizer','mistralai/Mistral-7B-Instruct-v0.2','--strict-schema',
 '--output',str(W/'base_labels/gsm8k_test.jsonl')],check=True)
subprocess.run(['python','/content/judge_pipeline_v1_1.py','entropy',
 '--generated',G,'--engine','exact','--strict-schema',
 '--output',str(W/'entropy/gsm8k_test.jsonl')],check=True)
```

`--engine exact` is safe *only for this GSM8K numeric branch*; it is **not** a replacement for DeBERTa on non-numeric questions. Samples that lack parseable numbers retain null entropy, an explicit failure, and ten placeholder cluster IDs.

## E. Fit ONE threshold on all train data and export eight files

After all eight split files have matching `outputs/work/base_labels/` and `outputs/work/entropy/` files:

```python
!python /content/full_dataset_readiness.py finalize \
  --generations-dir /content/outputs/generations \
  --base-labels-dir /content/outputs/work/base_labels \
  --entropy-dir /content/outputs/work/entropy \
  --output-dir /content/outputs/labels \
  --full
```

It requires all eight split files with the full SCHEMA counts. It chooses the threshold from available `triviaqa_train`, `nq_open_train`, and `web_questions_train` entropy records only, then applies that SAME cutoff to validation and held-out test splits. It writes only the nine official stage-2 label fields, matched on ID, and retains nulls. The threshold is written to `outputs/labels/se_threshold.json`. Use a **new output directory** if re-running; the command refuses to overwrite by default.

## Limitations and decisions to agree with the team

1. **Source EOS must be corrected by Natalie** on original generation outputs (and logprob lengths checked), before final Jenny positions and full export.
2. **Span-decoded equality** must follow the team's agreed interpretation. Some exact answer substrings do not coincide with token boundaries; don't retokenize text to invent positions.
3. **Entropy choice:** sample frequency entropy `-sum p(cluster) log p(cluster)`, versus likelihood-weighted semantic entropy. The existing pipeline uses the former.
4. **Remaining nulls:** valid and expected when extraction is ambiguous. Do not manually force every record to have a score.
5. **Label accuracy:** do a small, predefined, blind random audit (e.g. 100 questions) rather than hand-editing cases selected based on the model's prediction. Keep a log of corrections.
6. This package's automated tests cover structural logic, not actual 5,500-question inference. GPU throughput and real-data accuracy still require validation on received files.

## Repo compatibility changes (Jenny, 16 Dec 2026)

- Dataset names follow the repo: `nq_open` and `web_questions` (not `nq` / `webq`), matching `data/splits/`, record ids and file names.
- A trailing `</s>` (id 2) in `greedy_token_ids` is accepted, as the repo `SCHEMA.md` on `main` specifies; it is counted in `greedy_eos_trailing` but not an error. It decodes to an empty string, so answer spans never include it. The 5,500 full-run records are not regenerated.
- `--split-ids` accepts the repo split format (`{"items": [{"id": ...}]}`) as well as a plain list of ids.
- Result: `audit --full --split-ids` passes on all 8 full-run files (ready_under_schema = true).
- In-domain test splits (`triviaqa_test`, `nq_open_test`, `web_questions_test`, 300 each, added to `main` by Natalie on 16 Dec) are accepted. `finalize --full` requires the 8 core files and labels the in-domain test files too when they are present, using the same train-fitted threshold.
- `--backend vllm` (judge runner and `sample_semantic_v2_1.py extract`): same prompts and parsing as `local`, but batched through vLLM in float16 (not 4-bit). Add `--tensor-parallel-size 2` on Kaggle's 2x T4. Answers are cached next to the outputs, so a rerun resumes.
