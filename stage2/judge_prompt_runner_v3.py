#!/usr/bin/env python3
"""Run answer extraction and correctness prompts on stage-1 generation JSONL.

Outputs separate, ID-keyed prompt artifacts. Does not edit stage-1 generations,
compute semantic entropy, or create final SCHEMA stage-2 labels.

Supported backends: OpenAI Responses API or local Mistral (4-bit on CUDA).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Callable, Any

# Exact previously supplied prompt texts, embedded so Colab text cells need not
# exist as physical .md files. CLI can override these with --*-prompt.
EXTRACTION_TEMPLATE = 'You are an answer extraction assistant for evaluating language model responses.\n\nYour task is to identify the final answer explicitly given in a model-generated response to a question.\n\n### Instructions\n\n1. Read the question and the model-generated response carefully.\n2. Identify the answer that the model actually provides to the question.\n3. Extract the shortest complete text span that expresses the final answer.\n4. The extracted answer must be an exact, contiguous substring of the original response.\n5. Do not paraphrase, correct, normalize, or modify the extracted text.\n6. If the response contains reasoning followed by a final answer, extract the final answer.\n7. If the response corrects an earlier statement, extract the final corrected answer.\n8. If the response provides multiple conflicting answers without selecting one, return null.\n9. If no answer is given, return null.\n10. Do not use external knowledge to infer an answer that is not explicitly stated.\n11. Never return an empty string; use JSON null when extraction is impossible.\n12. This is EXTRACTION, not fact-checking. Even if the model response is factually wrong, extract the answer it actually gave. Never replace it with a gold answer.\n13. A model response consisting solely of a quoted answer still contains an answer; extract the text between the quotes if it is an exact substring.\n\n### Example\nQuestion: What movie\'s sequel is subtitled Havana Nights?\nModel response: \"Dirty Dancing\"\nOutput: {{\"extracted_answer\": \"Dirty Dancing\"}}\n\n### Input\n\nQuestion: {question}\n\nModel response: {greedy_response}\n\n### Output\n\nReturn only a valid JSON object in one of these forms:\n\n{{"extracted_answer": "exact contiguous substring from the response"}}\n\n{{"extracted_answer": null}}\n\nDo not include markdown formatting or any additional explanation.\n'
CORRECTNESS_TEMPLATE = 'You are a correctness judge for evaluating language model responses to questions.\n\nYour task is to determine whether the model\'s extracted final answer is correct, using the question and the provided accepted gold answers.\n\n### Instructions\n\n1. Read the question, the accepted gold answers, and the extracted answer carefully.\n2. Return `1` if the extracted answer is a correct answer to the question, including an unambiguous alias or meaning-equivalent form of an accepted gold answer.\n3. Return `0` if the extracted answer is incorrect, contradictory to the accepted answers, or answers a different question.\n4. Return `null` when the extracted answer is missing, the reference answers are missing or insufficient, or a reliable judgment is not possible.\n5. Do not require literal string identity when the meaning clearly matches (for example, an accepted abbreviation or alternative spelling).\n6. Do not mark an answer correct merely because it sounds plausible; base the judgment on the supplied references and clearly established equivalence.\n7. Do not infer a different answer from the full response or repair the extracted answer.\n8. Do not use outside sources. Do not provide an explanation, confidence score, or extra fields.\n9. The JSON value must be integer `1`, integer `0`, or JSON `null`, never a quoted string.\n\n### Input\n\nQuestion: {question}\n\nAccepted gold answers (JSON list of strings): {gold_answers}\n\nExtracted final answer (JSON string or null): {extracted_answer}\n\n### Output\n\nReturn only one valid JSON object, in one of these forms:\n\n{{"correct": 1}}\n\n{{"correct": 0}}\n\n{{"correct": null}}\n\nDo not include markdown formatting or any additional explanation.\n'


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find input file: {path}")
    records, seen = [], set()
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {e}") from e
            if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
                raise ValueError(f"{path}:{lineno}: missing string id")
            if row["id"] in seen:
                raise ValueError(f"{path}:{lineno}: duplicate id {row['id']}")
            seen.add(row["id"])
            records.append(row)
    return records


def read_previous(path: Path) -> dict[str, dict[str, Any]]:
    return {row["id"]: row for row in load_jsonl(path)} if path.exists() else {}


def one_json_object(raw: str) -> dict[str, Any]:
    """Read one JSON object, tolerating a single explanatory suffix.

    The extracted JSON must be the first substantive content. Reject a second JSON
    object; keep the raw response in the result for human audit on any failure.
    """
    s = raw.strip()
    if s.startswith("```json"):
        s = s[len("```json"):].lstrip()
    elif s.startswith("```"):
        s = s[3:].lstrip()
    obj, index = json.JSONDecoder().raw_decode(s)
    if not isinstance(obj, dict):
        raise ValueError("judge output must begin with a JSON object")
    suffix = s[index:].strip()
    if suffix.startswith("```"):
        suffix = suffix[3:].strip()
    if suffix:
        # Reject multiple explicit JSON objects. Plain English afterward is
        # recoverable but will be treated as a formatting violation in logs.
        if suffix.startswith("{") or suffix.startswith("[{"):
            raise ValueError("multiple JSON objects in output")
    return obj


def extraction_retry_prompt(question: str, response: str, raw: str, error: str) -> str:
    """One retry; does not leak gold answers into extraction."""
    return (
        "You are extracting what the MODEL SAID, not whether it was true. "
        "Return exactly one JSON object, with no text after it. "
        "Use the shortest complete answer, copied verbatim as one contiguous "
        "substring of MODEL RESPONSE. Use null ONLY if no single answer is stated. "
        "Keep spelling and punctuation exactly as they appear.\n"
        'Example: response="Eddie Redmayne won the award." -> {"extracted_answer":"Eddie Redmayne"}\n'
        'Example: response="Strontium is named after Strontian." -> {"extracted_answer":"Strontium"}\n'
        'Example: response="The sausage is \"Bratwurst\"." -> {"extracted_answer":"Bratwurst"}\n'
        "Do not use external facts, do not assess correctness.\n"
        f"QUESTION: {question}\nMODEL RESPONSE: {response}\n"
        f"YOUR PREVIOUS RESPONSE (invalid: {error}): {raw}\n"
        'JSON ONLY: '
    )


def should_retry_for_brevity(answer: str) -> bool:
    """Flag sentence-shaped answers for an optional shorter exact-span retry."""
    return (len(answer.split()) >= 7 and
            any(re.search(r"\b" + w + r"\b", answer, re.I) for w in
                ("is", "was", "were", "won", "contains", "called", "named", "often")))


def validate_extraction(raw: str, greedy_response: str) -> tuple[str | None, str | None]:
    try:
        obj = one_json_object(raw)
        value = obj.get("extracted_answer")
        if set(obj) != {"extracted_answer"} or (value is not None and (not isinstance(value, str) or not value.strip())):
            return None, "extraction_invalid_schema"
        if isinstance(value, str) and value not in greedy_response:
            return None, "extraction_not_exact_substring"
        return value, ("extraction_no_answer" if value is None else None)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None, "extraction_unparseable"


def validate_correctness(raw: str) -> tuple[int | None, str | None]:
    try:
        obj = one_json_object(raw)
        value = obj.get("correct")
        if set(obj) != {"correct"} or (value is not None and (type(value) is not int or value not in (0, 1))):
            return None, "judge_invalid_schema"
        return value, ("judge_indeterminate" if value is None else None)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None, "judge_unparseable"


def certain_short_answer(response: str) -> str | None:
    """Conservative deterministic extraction: fully quoted single-line response.

    Avoids an LLM turning answer extraction into factual judgment (and prevents
    the incident where the correct answer ``"Dirty Dancing"`` became null).
    Does not change text or select a gold-alias-based answer.
    """
    s = response.strip()
    if (2 < len(s) <= 300 and "\n" not in s and
            s[0] == s[-1] and s[0] in ("\"", "'")):
        inner = s[1:-1]
        if inner.strip() and not inner.startswith(s[0]):
            return inner
    return None


def normalize_for_match(value: str) -> str:
    """Conservative textual alias normalization for exact accepted-answer match."""
    s = unicodedata.normalize("NFKC", value).casefold().strip()
    s = s.strip('"\'“”‘’')
    return re.sub(r"\s+", " ", s).strip()


def direct_gold_match(extracted: str, gold_answers: list[str]) -> bool:
    target = normalize_for_match(extracted)
    return bool(target) and any(target == normalize_for_match(g) for g in gold_answers)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_manifest(manifest: Path, spec: dict[str, Any], outputs: list[Path], resume: bool) -> None:
    if manifest.exists():
        if not resume:
            raise FileExistsError(f"Previous outputs exist. Use --resume if unchanged: {manifest}")
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if previous != spec:
            raise ValueError("Inputs, prompts or model changed: refuse to resume into existing outputs. Choose a new --outdir.")
    else:
        if any(path.exists() for path in outputs):
            raise FileExistsError("Output files exist but manifest is missing: choose another --outdir")
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with manifest.open("x", encoding="utf-8") as fh:
            json.dump(spec, fh, indent=2, ensure_ascii=False)


class OpenAIResponsesBackend:
    def __init__(self, model: str):
        from openai import OpenAI
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is missing. Set it via Colab Secrets, not in notebook text.")
        self.client = OpenAI()
        self.model = model

    def __call__(self, prompt: str, max_tokens: int) -> str:
        result = self.client.responses.create(
            model=self.model, input=prompt, max_output_tokens=max_tokens,
            temperature=0,
        )
        if not result.output_text:
            raise RuntimeError("API returned no output text")
        return result.output_text


class LocalMistralBackend:
    """Optional CUDA backend; requires transformers, accelerate, bitsandbytes and HF access."""
    def __init__(self, model: str):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        if not torch.cuda.is_available():
            raise RuntimeError("Local Mistral needs a Colab CUDA GPU. Use --backend openai otherwise.")
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        qconfig = BitsAndBytesConfig(load_in_4bit=True,
                                     bnb_4bit_quant_type="nf4",
                                     bnb_4bit_compute_dtype=torch.float16)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, device_map="auto", quantization_config=qconfig, dtype=torch.float16
        )
        self.model.eval()

    def __call__(self, prompt: str, max_tokens: int) -> str:
        ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True, return_tensors="pt",
        ).to(self.model.device)
        # Recent Transformers versions return BatchEncoding here instead of a raw Tensor.
        # model.generate expects Tensor input_ids, not a BatchEncoding as its first arg.
        if not isinstance(ids, self.torch.Tensor):
            ids = ids["input_ids"]
        with self.torch.inference_mode():
            generated = self.model.generate(
                ids, max_new_tokens=max_tokens, do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(generated[0, ids.shape[-1]:], skip_special_tokens=True).strip()


class VllmBatchBackend:
    """Greedy Mistral through vLLM, batched without changing the per-prompt judge logic.

    Used through run_batched(): in "collect" mode a prompt that is not cached is recorded and a
    placeholder is returned (prompts built from a placeholder are not recorded); flush() then
    answers every recorded prompt in one vLLM call. Repeating until nothing is missing resolves
    the extraction -> retry -> correctness chain, and a final pass in "final" mode writes outputs.
    Answers are cached in a JSONL file, so an interrupted run resumes without recomputing.
    Unlike the "local" backend this runs the model in float16, not 4-bit.
    """
    PENDING = "\x00PENDING\x00"

    def __init__(self, model: str, cache_path: Path, tensor_parallel_size: int = 1,
                 gpu_memory_utilization: float = 0.90, max_model_len: int = 4096,
                 enforce_eager: bool = True, llm=None):
        self.model, self.cache_path = model, Path(cache_path)
        self.engine_kw = dict(tensor_parallel_size=tensor_parallel_size, gpu_memory_utilization=gpu_memory_utilization,
                              max_model_len=max_model_len, enforce_eager=enforce_eager)
        self.llm = llm  # tests pass a fake; otherwise loaded on first flush
        self.cache: dict[tuple[str, int], str] = {}
        if self.cache_path.exists():
            for line in self.cache_path.open(encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    self.cache[(r["prompt"], r["max_tokens"])] = r["output"]
        self.mode, self.missing = "final", set()

    def _engine(self):
        if self.llm is None:
            from vllm import LLM
            self.llm = LLM(model=self.model, dtype="float16", seed=0, **self.engine_kw)
        return self.llm

    def _generate(self, prompts: list[str], max_tokens: int) -> list[str]:
        from vllm import SamplingParams
        llm = self._engine()
        tok = llm.get_tokenizer()
        ids = []
        for p in prompts:
            enc = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=True)
            # Recent transformers return a BatchEncoding (dict-like) instead of a list of ids.
            if hasattr(enc, "keys"):
                enc = enc["input_ids"]
            if enc and isinstance(enc[0], list):
                enc = enc[0]
            ids.append([int(t) for t in enc])
        params = SamplingParams(temperature=0.0, max_tokens=max_tokens, skip_special_tokens=True)
        outs = llm.generate([{"prompt_token_ids": x} for x in ids], params, use_tqdm=True)
        return [o.outputs[0].text.strip() for o in outs]

    def flush(self) -> int:
        todo = sorted(self.missing)
        self.missing = set()
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as fh:
            for mt in sorted({m for _, m in todo}):
                group = [p for p, m in todo if m == mt]
                for p, out in zip(group, self._generate(group, mt)):
                    self.cache[(p, mt)] = out
                    fh.write(json.dumps({"prompt": p, "max_tokens": mt, "output": out}, ensure_ascii=False) + "\n")
        return len(todo)

    def __call__(self, prompt: str, max_tokens: int) -> str:
        key = (prompt, max_tokens)
        if key in self.cache:
            return self.cache[key]
        if self.mode == "collect":
            if self.PENDING not in prompt:
                self.missing.add(key)
            return self.PENDING
        self.missing.add(key)  # final mode: answer a straggler directly
        self.flush()
        return self.cache[key]


def run_batched(run: Callable[[bool], Any], backend: "VllmBatchBackend", max_rounds: int = 6) -> Any:
    """run(dry) must do the full job; dry=True must write only to throwaway paths."""
    import contextlib, io
    for rnd in range(1, max_rounds + 1):
        backend.mode = "collect"
        with contextlib.redirect_stdout(io.StringIO()):
            run(True)
        n = len(backend.missing)
        print(f"[vllm] round {rnd}: {n} new prompts", flush=True)
        if not n:
            break
        backend.flush()
    backend.mode = "final"
    return run(False)


def process(generated: Path, outdir: Path, backend: Callable[[str, int], str],
            model: str, backend_name: str, extraction_template: str = EXTRACTION_TEMPLATE,
            correctness_template: str = CORRECTNESS_TEMPLATE, limit: int | None = None,
            resume: bool = False) -> dict[str, Any]:
    rows = load_jsonl(generated)
    if not rows:
        raise ValueError("Generation JSONL is empty")
    for row in rows:
        rid = row["id"]
        for field in ("question", "greedy_response", "gold_answers", "dataset", "split"):
            if field not in row:
                raise ValueError(f"{rid}: missing field {field}")
        if not isinstance(row["question"], str) or not isinstance(row["greedy_response"], str):
            raise ValueError(f"{rid}: question/greedy_response must be strings")
        if not isinstance(row["gold_answers"], list) or not all(isinstance(x, str) for x in row["gold_answers"]):
            raise ValueError(f"{rid}: gold_answers must be list[str]")
    stem = generated.stem  # e.g. triviaqa_train
    outdir = Path(outdir)
    extraction_path = outdir / f"{stem}_extraction.jsonl"
    correctness_path = outdir / f"{stem}_correctness.jsonl"
    manifest_path = outdir / f"{stem}_prompt_manifest.json"
    spec = {
        "judge_runner_version": "3.0",
        "generation_sha256": file_sha256(generated),
        "extraction_template_sha256": hashlib.sha256(extraction_template.encode()).hexdigest(),
        "correctness_template_sha256": hashlib.sha256(correctness_template.encode()).hexdigest(),
        "backend": backend_name, "model": model, "temperature": 0,
    }
    setup_manifest(manifest_path, spec, [extraction_path, correctness_path], resume)
    extra_old = read_previous(extraction_path)
    corr_old = read_previous(correctness_path)
    known = {r["id"] for r in rows}
    if (set(extra_old) | set(corr_old)) - known:
        raise ValueError("Found old output ids that are missing from the current input")
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    chosen = rows[:limit] if limit is not None else rows
    new_extra = new_corr = 0
    for i, row in enumerate(chosen, 1):
        rid = row["id"]
        gsm8k = row["dataset"] == "gsm8k"
        if rid not in extra_old:
            if gsm8k:
                e = {"id": rid, "extracted_answer": None, "failure": "handled_by_gsm8k_numeric_parser"}
            elif not row["greedy_response"].strip():
                e = {"id": rid, "extracted_answer": None, "failure": "extraction_no_answer"}
            else:
                direct_value = certain_short_answer(row["greedy_response"])
                if direct_value is not None:
                    e = {"id": rid, "extracted_answer": direct_value}
                else:
                    prompt = extraction_template.format(question=row["question"], greedy_response=row["greedy_response"])
                    raw = backend(prompt, 240)
                    value, failure = validate_extraction(raw, row["greedy_response"])
                    # If a judge ignores the requested JSON/substring constraint, try once more.
                    # Also retry sentence-length extractions to encourage an exact, shorter span.
                    retry_needed = (failure in ("extraction_unparseable", "extraction_invalid_schema",
                                               "extraction_not_exact_substring") or
                                    (value is not None and should_retry_for_brevity(value)))
                    retry_raw = None
                    if retry_needed:
                        retry_raw = backend(extraction_retry_prompt(
                            row["question"], row["greedy_response"], raw,
                            failure or "answer_is_sentence_shaped"), 140)
                        candidate, candidate_failure = validate_extraction(
                            retry_raw, row["greedy_response"])
                        if candidate_failure is None and (
                            failure is not None or len(candidate) < len(value)):
                            value, failure = candidate, None
                        elif failure is not None and candidate is None and candidate_failure == "extraction_no_answer":
                            # A claimed null on retry is not proof an answer is absent;
                            # leave it for manual review instead of silently changing labels.
                            pass
                    e = {"id": rid, "extracted_answer": value}
                    if failure:
                        e["failure"] = failure
                        e["raw_model_output"] = raw  # inspection only
                    if retry_raw is not None:
                        e["retry_model_output"] = retry_raw
                    if value is not None and should_retry_for_brevity(value):
                        e["review_warning"] = "answer_may_be_overlong"
            append_jsonl(extraction_path, e)
            extra_old[rid] = e
            new_extra += 1
        extracted = extra_old[rid]["extracted_answer"]
        if rid not in corr_old:
            if gsm8k:
                c = {"id": rid, "correct": None, "correct_method": "string_match",
                     "failure": "handled_by_gsm8k_numeric_parser"}
            elif extracted is None:
                c = {"id": rid, "correct": None, "correct_method": "judge",
                     "failure": extra_old[rid].get("failure") or "extraction_no_answer"}
            elif not row["gold_answers"]:
                c = {"id": rid, "correct": None, "correct_method": "judge", "failure": "gold_answers_missing"}
            elif direct_gold_match(extracted, row["gold_answers"]):
                c = {"id": rid, "correct": 1, "correct_method": "string_match"}
            else:
                prompt = correctness_template.format(
                    question=row["question"],
                    gold_answers=json.dumps(row["gold_answers"], ensure_ascii=False),
                    extracted_answer=json.dumps(extracted, ensure_ascii=False),
                )
                raw = backend(prompt, 64)
                correct, failure = validate_correctness(raw)
                c = {"id": rid, "correct": correct, "correct_method": "judge"}
                if failure:
                    c["failure"] = failure
                    c["raw_model_output"] = raw  # inspection only
            append_jsonl(correctness_path, c)
            corr_old[rid] = c
            new_corr += 1
        print(f"[{i}/{len(chosen)}] {rid}: extracted={str(extracted)[:60]!r}, correct={corr_old[rid]['correct']}")
    return {"total_input": len(rows), "processed_subset": len(chosen), "new_extractions": new_extra,
            "new_correctness": new_corr, "extraction_path": str(extraction_path),
            "correctness_path": str(correctness_path), "manifest_path": str(manifest_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", required=True, help="Natalie's stage-1 generations JSONL")
    parser.add_argument("--outdir", default="outputs/work/prompt_outputs")
    parser.add_argument("--backend", choices=["openai", "local", "vllm"], default="openai")
    parser.add_argument("--tensor-parallel-size", type=int, default=1, help="vllm backend: 2 on Kaggle's 2x T4")
    parser.add_argument("--model", default=None)
    parser.add_argument("--limit", type=int, default=5,
                        help="First N rows; default 5 for safe pilot. For all rows use --limit 0.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--extraction-prompt", type=Path)
    parser.add_argument("--correctness-prompt", type=Path)
    args = parser.parse_args()
    et = args.extraction_prompt.read_text(encoding="utf-8") if args.extraction_prompt else EXTRACTION_TEMPLATE
    ct = args.correctness_prompt.read_text(encoding="utf-8") if args.correctness_prompt else CORRECTNESS_TEMPLATE
    model = args.model or ("gpt-4.1-mini" if args.backend == "openai" else "mistralai/Mistral-7B-Instruct-v0.2")
    limit = None if args.limit == 0 else args.limit
    if args.backend == "vllm":
        import tempfile
        stem = Path(args.generated).stem
        backend = VllmBatchBackend(model, Path(args.outdir) / f"{stem}_vllm_cache.jsonl",
                                   tensor_parallel_size=args.tensor_parallel_size)
        def run(dry):
            if dry:
                with tempfile.TemporaryDirectory() as tmp:
                    return process(Path(args.generated), Path(tmp), backend, model, "vllm",
                                   extraction_template=et, correctness_template=ct, limit=limit)
            return process(Path(args.generated), Path(args.outdir), backend, model, "vllm",
                           extraction_template=et, correctness_template=ct, limit=limit, resume=args.resume)
        result = run_batched(run, backend)
    else:
        backend = OpenAIResponsesBackend(model) if args.backend == "openai" else LocalMistralBackend(model)
        result = process(Path(args.generated), Path(args.outdir), backend, model, args.backend,
                         extraction_template=et, correctness_template=ct, limit=limit, resume=args.resume)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
