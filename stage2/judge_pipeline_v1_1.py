#!/usr/bin/env python3
"""Seongjun's independently writable, ID-joined judging stages for an NLP final project.

Commands: join, entropy, fit-threshold, apply-labels, evaluate, audit, audit-report.
Does NOT train or fine-tune Mistral or NLI models. Requires existing prompt outputs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import statistics
import unicodedata
from decimal import Decimal, InvalidOperation
from collections import Counter
from pathlib import Path
from typing import Any


def load_jsonl(path: str) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{i}: invalid JSON: {exc}") from exc
            if not isinstance(item, dict) or not isinstance(item.get("id"), (str, int)):
                raise ValueError(f"{path}:{i}: expected object with id")
            rows.append(item)
    ids = [str(r["id"]) for r in rows]
    duplicates = [key for key, n in Counter(ids).items() if n > 1]
    if duplicates:
        raise ValueError(f"Duplicate ids in {path}: {duplicates[:5]}")
    return rows


def dump_jsonl(path: str, rows: list[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing stage output: {target}")
    with target.open("x", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")


def load_many_jsonl(paths: list[str]) -> list[dict[str, Any]]:
    rows = [row for path in paths for row in load_jsonl(path)]
    ids = [str(row["id"]) for row in rows]
    dup = [key for key, count in Counter(ids).items() if count > 1]
    if dup:
        raise ValueError(f"Duplicate ids across input files: {dup[:5]}")
    return rows


# Dataset names as used in the repo's data/splits, record ids and generation file names.
DATASETS = {"triviaqa", "nq_open", "web_questions", "popqa", "gsm8k"}


def validate_generation_contract(rows: list[dict]) -> None:
    """Validate stage 1 records as required by TEAM_SCHEMA.md v1.0."""
    required = {"id", "dataset", "split", "question", "gold_answers", "prompt_token_ids",
                "greedy_response", "greedy_token_ids", "greedy_token_logprobs", "samples", "gen_config"}
    datasets = DATASETS
    splits = {"train", "val", "test"}
    for row in rows:
        key = row.get("id")
        missing = required - row.keys()
        if missing:
            raise ValueError(f"{key}: missing stage 1 fields {sorted(missing)}")
        if not isinstance(key, str) or not key or row["dataset"] not in datasets or row["split"] not in splits:
            raise ValueError(f"{key}: invalid id/dataset/split")
        if row["dataset"] in {"popqa", "gsm8k"} and row["split"] != "test":
            raise ValueError(f"{key}: held-out dataset must be test split")
        if not isinstance(row["question"], str) or not isinstance(row["greedy_response"], str):
            raise ValueError(f"{key}: question and greedy_response must be strings")
        if not isinstance(row["gold_answers"], list) or not all(isinstance(x, str) for x in row["gold_answers"]):
            raise ValueError(f"{key}: gold_answers must be a list of strings")
        ids, pids, lp = row["greedy_token_ids"], row["prompt_token_ids"], row["greedy_token_logprobs"]
        if (not isinstance(ids, list) or not isinstance(pids, list) or
                not all(type(x) is int and x >= 0 for x in ids + pids) or
                not isinstance(lp, list) or len(ids) != len(lp) or
                not all(type(x) in (int, float) and math.isfinite(x) for x in lp)):
            raise ValueError(f"{key}: token ids/logprobs are invalid or mismatched")
        if not isinstance(row["gen_config"], dict):
            raise ValueError(f"{key}: gen_config must be an object")
        samples = row["samples"]
        if not isinstance(samples, list) or len(samples) != 10:
            raise ValueError(f"{key}: exactly ten samples required")
        for i, sample in enumerate(samples):
            if (not isinstance(sample, dict) or not isinstance(sample.get("text"), str) or
                    type(sample.get("total_logprob")) not in (int, float) or
                    not math.isfinite(sample["total_logprob"])):
                raise ValueError(f"{key}: sample {i} must have text and finite total_logprob")


def as_index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(r["id"]): r for r in rows}


def ensure_same_ids(base: dict, other: dict, label: str) -> None:
    missing, extra = sorted(base.keys() - other.keys()), sorted(other.keys() - base.keys())
    if missing or extra:
        raise ValueError(f"{label}: missing ids {missing[:5]}, extra ids {extra[:5]}")


# Numeric final answer, matching the exact textual pattern stated in TEAM_SCHEMA.md.
# Also accepts "final answer", "approximately", a leading "<", currency signs and bold markers before the number
# ("The answer is $44.", "The answer is approximately $266.67"); the first full run missed 161/500 greedy answers.
_GSM8K_NUMBER = re.compile(r"(?i)\bthe\s+(?:final\s+)?answer\s+is\s*[:#]?\s*(?:approximately\s+|about\s+|around\s+)?<?\**\s*(?:[$€£]|\\\$)?\s*\**([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)")


def gsm8k_answer(response: str) -> str | None:
    matches = list(_GSM8K_NUMBER.finditer(response))
    return matches[-1].group(1) if matches else None


def normalized_number(value: str | None) -> Decimal | None:
    if value is None:
        return None
    try:
        d = Decimal(value.replace(",", "").strip())
    except (InvalidOperation, AttributeError):
        return None
    return d if d.is_finite() else None


def gsm8k_correct(response: str, gold_answers: list[str]) -> int | None:
    value = normalized_number(gsm8k_answer(response))
    if value is None or not gold_answers:
        return None
    golds = [normalized_number(a) for a in gold_answers]
    if any(v is None for v in golds):
        return None
    return int(value in golds)


def find_exact_answer(response: str, answer: str | None) -> dict[str, Any]:
    if not isinstance(answer, str) or not answer.strip():
        return {"answer_char_span": None, "match_status": "empty_answer"}
    # Do not normalize or silently change an answer the extraction model supplied.
    starts = [m.start() for m in re.finditer(re.escape(answer), response)]
    if not starts:
        return {"answer_char_span": None, "match_status": "not_exact_substring"}
    # Multiple identical occurrences are intrinsically ambiguous for answer-token probing.
    start = starts[-1]
    return {
        "answer_char_span": [start, start + len(answer)],
        "match_status": "unique" if len(starts) == 1 else "ambiguous_last_occurrence",
    }


def get_offsets(row: dict, tokenizer: Any | None) -> tuple[list[list[int]] | None, str]:
    response = row.get("greedy_response")
    offsets = row.get("greedy_token_offsets")
    ids = row.get("greedy_token_ids")
    if isinstance(offsets, list):
        if not all(isinstance(pair, list) and len(pair) == 2 and
                   all(isinstance(x, int) for x in pair) and 0 <= pair[0] <= pair[1] <= len(response)
                   for pair in offsets):
            raise ValueError(f"Invalid greedy_token_offsets for id {row['id']}")
        if ids is not None and len(ids) != len(offsets):
            raise ValueError(f"Token count/offset count differ for id {row['id']}")
        if any(offsets[i][0] < offsets[i - 1][1] for i in range(1, len(offsets))):
            raise ValueError(f"Overlapping or out-of-order token offsets for id {row['id']}")
        return offsets, "provided_offsets"
    if ids is None:
        return None, "missing_token_ids_and_offsets"
    if tokenizer is None:
        return None, "tokenizer_required_for_token_ids"

    # Decode original saved token IDs; never re-tokenize the answer text to infer token IDs.
    def decode(seq):
        return tokenizer.decode(seq, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    full = decode(ids)
    if full != response:
        return None, "saved_ids_decode_differently_from_response"
    prefixes = [decode(ids[:k]) for k in range(len(ids) + 1)]
    if prefixes[0] != "" or any(not full.startswith(p) for p in prefixes):
        return None, "unstable_prefix_decoding"
    ends = [len(p) for p in prefixes]
    if any(ends[i] < ends[i - 1] for i in range(1, len(ends))):
        return None, "nonmonotonic_token_decoding"
    return [[ends[k], ends[k + 1]] for k in range(len(ids))], "decoded_original_ids"


def char_to_token_span(char_span: list[int] | None, offsets: list[list[int]] | None) -> list[int] | None:
    if char_span is None or offsets is None:
        return None
    a, b = char_span
    if not (0 <= a < b):
        return None
    intersecting = [i for i, (start, end) in enumerate(offsets) if start < b and end > a]
    if not intersecting:
        return None
    if offsets[intersecting[0]][0] > a or offsets[intersecting[-1]][1] < b:
        return None
    if any(offsets[i][0] > offsets[i-1][1] for i in intersecting[1:]):
        return None
    return [intersecting[0], intersecting[-1] + 1]  # exclusive endpoint


def parse_correct(value: Any) -> int | None:
    if type(value) is int and value in (0, 1):
        return value
    if value is None:
        return None
    raise ValueError(f"correct must be JSON integer 0/1/null, got {value!r}")


def join_stages(generated: list[dict], extractions: list[dict], correctness: list[dict],
                tokenizer: Any = None, exact_span_validation: bool = False) -> list[dict]:
    gi, ei, ci = as_index(generated), as_index(extractions), as_index(correctness)
    # GSM8K uses deterministic numerical extraction/correctness, not model judges.
    non_gsm = {key for key, row in gi.items() if row.get("dataset") != "gsm8k"}
    for source, label in ((ei, "extraction"), (ci, "correctness")):
        missing = non_gsm - set(source)
        extra = set(source) - set(gi)
        if missing or extra:
            raise ValueError(f"{label}: missing non-GSM ids {sorted(missing)[:5]}, extra ids {sorted(extra)[:5]}")
    output = []
    for key, row in gi.items():
        response = row.get("greedy_response")
        if not isinstance(response, str):
            raise ValueError(f"{key}: greedy_response must be a string")
        is_gsm = row.get("dataset") == "gsm8k"
        extracted = gsm8k_answer(response) if is_gsm else ei[key].get("extracted_answer")
        if extracted is not None and not isinstance(extracted, str):
            raise ValueError(f"{key}: extracted_answer must be a string or null")
        # GSM8K correctness does not use an LLM judge.
        correct = (gsm8k_correct(response, row.get("gold_answers", [])) if is_gsm
                   else parse_correct(ci[key].get("correct")))
        method = "string_match" if is_gsm else ci[key].get("correct_method", "judge")
        if method not in ("string_match", "judge"):
            raise ValueError(f"{key}: invalid correct_method {method!r}")
        judge_extracted = ci.get(key, {}).get("extracted_answer")
        disagree = not is_gsm and judge_extracted is not None and judge_extracted != extracted
        char_match = find_exact_answer(response, extracted)
        offsets, source = get_offsets(row, tokenizer)
        span = char_to_token_span(char_match["answer_char_span"], offsets)
        if span is not None:
            span_status = char_match["match_status"]
        elif char_match["answer_char_span"] is None:
            span_status = char_match["match_status"]
        else:
            span_status = source if offsets is None else "unalignable_char_to_token"
        # Strict v1.0 demands decode(saved response token span) == extracted_answer.
        # This often fails on leading-whitespace tokens; never silently hide that mismatch.
        if exact_span_validation and span is not None:
            if tokenizer is None or row.get("greedy_token_ids") is None:
                span_status = "span_decode_verification_unavailable"
                span = None
            else:
                decoded = tokenizer.decode(row["greedy_token_ids"][span[0]:span[1]],
                                           skip_special_tokens=True, clean_up_tokenization_spaces=False)
                if decoded != extracted:
                    span_status = "decoded_span_mismatch"
                    span = None
        probs = row.get("greedy_token_logprobs")
        if probs is not None:
            if not isinstance(probs, list) or any(type(v) not in (float, int) or not math.isfinite(v) for v in probs):
                raise ValueError(f"{key}: greedy_token_logprobs must be finite numbers")
            if row.get("greedy_token_ids") is not None and len(row["greedy_token_ids"]) != len(probs):
                raise ValueError(f"{key}: token IDs and log-probs lengths differ")
            if offsets is not None and len(offsets) != len(probs):
                raise ValueError(f"{key}: token offsets and log-probs lengths differ")
        answer_probs = probs[span[0]:span[1]] if probs is not None and span is not None else None
        prompt_ids = row.get("prompt_token_ids")
        absolute_last = (len(prompt_ids) + span[1] - 1) if (isinstance(prompt_ids, list) and span is not None) else None
        failure = None
        if correct is None:
            failure = "number_not_found_or_invalid_gold" if is_gsm else (ci[key].get("failure") or "judge_unparseable")
        if span is None:
            failure = span_status if failure is None else failure
        output.append({
            "id": row["id"], "dataset": row.get("dataset"), "split": row.get("split"),
            "question": row.get("question"), "gold_answers": row.get("gold_answers"),
            "greedy_response": response, "extracted_answer": extracted,
            "judge_extraction_disagrees": disagree,
            "answer_char_span": char_match["answer_char_span"],
            "answer_span": span, "answer_last_token_generated": (span[1] - 1 if span else None),
            "answer_last_token_absolute": absolute_last,
            "answer_span_status": span_status, "failure": failure,
            "correct": correct, "correct_method": method,
            "min_logprob_response": min(probs) if probs else None,
            "mean_logprob_response": statistics.fmean(probs) if probs else None,
            "min_logprob_answer": min(answer_probs) if answer_probs else None,
            "mean_logprob_answer": statistics.fmean(answer_probs) if answer_probs else None,
        })
    return output


def canonical(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


class ExactOnlyNLI:
    """Offline smoke-test ONLY. Not a scientifically valid semantic judge."""
    def predict_labels(self, pairs: list[tuple[str, str]]) -> list[str]:
        return ["entailment" if canonical(a) == canonical(b) else "neutral" for a, b in pairs]


class DebertaNLI:
    """Pretrained NLI judge; no training occurs. Downloads model weights on first use."""
    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-base", batch_size: int = 16):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError("Install requirements-nli.txt to use DeBERTa") from exc
        self.model = CrossEncoder(model_name)
        self.batch_size = batch_size
        mapping = self.model.model.config.id2label
        values = [str(mapping[i]).lower() for i in range(len(mapping))]
        expected = {"entailment", "neutral", "contradiction"}
        if set(values) == expected:
            self.mapping = values
        elif values == ["label_0", "label_1", "label_2"]:
            # Official cross-encoder/nli-deberta-v3-base model card order.
            self.mapping = ["contradiction", "entailment", "neutral"]
        else:
            raise ValueError(f"Unknown label mapping {mapping}; inspect model config before proceeding")

    def predict_labels(self, pairs: list[tuple[str, str]]) -> list[str]:
        if not pairs:
            return []
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        return [self.mapping[int(row.argmax())] for row in scores]


def equivalent(a: str, b: str, question: str, judge: Any, mode: str = "strict") -> bool:
    if canonical(a) == canonical(b):
        return True
    aa = f"Question: {question}\nAnswer: {a}"
    bb = f"Question: {question}\nAnswer: {b}"
    forward, reverse = judge.predict_labels([(aa, bb), (bb, aa)])
    if mode == "strict":
        return forward == reverse == "entailment"
    if mode == "non_defeating":
        return "contradiction" not in (forward, reverse) and "entailment" in (forward, reverse)
    raise ValueError(f"Unknown equivalence mode: {mode}")


def sample_text(s: str | dict) -> str:
    if isinstance(s, str):
        return s
    if isinstance(s, dict):
        val = s.get("text", s.get("response"))
        if isinstance(val, str):
            return val
    raise ValueError(f"Sample should be a string or dict with text/response: {s!r}")


def cluster_samples(samples: list, question: str, judge: Any, mode: str = "strict") -> dict:
    if not samples:
        raise ValueError("Cannot calculate entropy with zero samples")
    strings = [sample_text(s) for s in samples]
    groups: list[list[int]] = []
    for i, s in enumerate(strings):
        found = False
        for group in groups:
            rep = strings[group[0]]
            if equivalent(s, rep, question, judge, mode):
                group.append(i)
                found = True
                break
        if not found:
            groups.append([i])
    n = len(strings)
    entropy = -sum((len(g) / n) * math.log(len(g) / n) for g in groups)
    cluster_ids = [None] * n
    for group_id, group in enumerate(groups):
        for sample_index in group:
            cluster_ids[sample_index] = group_id
    return {
        "semantic_entropy": entropy, "n_samples": n, "cluster_sizes": [len(g) for g in groups],
        "cluster_ids": cluster_ids, "sample_clusters": groups,
        "cluster_representatives": [strings[g[0]] for g in groups],
        "entropy_estimator": "discrete_frequency_natural_log",
        "equivalence_mode": mode,
    }


def gsm8k_cluster_samples(samples: list) -> dict:
    if len(samples) != 10:
        raise ValueError("GSM8K needs exactly 10 samples")
    numbers = [normalized_number(gsm8k_answer(sample_text(s))) for s in samples]
    if all(v is None for v in numbers):
        raise ValueError("GSM8K: no sample has a final answer number")
    # Samples without a parsable number ("The answer is undefined.") form one shared no-answer cluster,
    # the same rule the factual path uses (__NO_ANSWER__ in sample_semantic_v2_1.cluster_all).
    numbers = [v if v is not None else "__NO_ANSWER__" for v in numbers]
    ids, seen = [], {}
    for number in numbers:
        if number not in seen:
            seen[number] = len(seen)
        ids.append(seen[number])
    groups = [[i for i, cluster_id in enumerate(ids) if cluster_id == c] for c in range(len(seen))]
    entropy = -sum((len(g) / len(samples)) * math.log(len(g) / len(samples)) for g in groups)
    return {"semantic_entropy": entropy, "n_samples": len(samples), "cluster_sizes": [len(g) for g in groups],
            "cluster_ids": ids, "sample_clusters": groups,
            "cluster_representatives": [str(numbers[g[0]]) for g in groups],
            "entropy_estimator": "discrete_frequency_natural_log", "equivalence_mode": "gsm8k_numeric"}


def entropy_rows(rows: list[dict], judge: Any, mode: str = "strict") -> list[dict]:
    output = []
    for row in rows:
        samples = row.get("samples", [])
        try:
            if not isinstance(samples, list) or len(samples) != 10:
                raise ValueError("invalid_sample_count")
            if row.get("dataset") == "gsm8k":
                info = gsm8k_cluster_samples(samples)
            else:
                info = cluster_samples(samples, row.get("question", ""), judge, mode)
            failure = None
        except (ValueError, RuntimeError) as exc:
            # Retain one cluster ID per sample even if numeric extraction failed.
            # IDs here are placeholders ONLY; entropy=null flags unusable grouping.
            info = {"semantic_entropy": None, "cluster_ids": list(range(10)),
                    "cluster_sizes": None, "sample_clusters": None, "cluster_representatives": None}
            failure = str(exc) if str(exc) in ("invalid_sample_count", "GSM8K sample missing final answer number") else "semantic_clustering_failed"
        output.append({"id": row["id"], "dataset": row.get("dataset"), "split": row.get("split"),
                       **info, "failure": failure})
    return output


def fit_threshold(rows: list[dict], allowed_splits: set[str]) -> dict:
    """1-D optimal 2-group within-cluster squared-error split on train ONLY.

    Candidate splits are BETWEEN distinct values, not at an arbitrary median.
    A degenerate all-equal train distribution yields all low labels.
    """
    if allowed_splits != {"train"}:
        raise ValueError("SCHEMA v1.0 only permits the train split to fit se_threshold")
    values = sorted(float(r["semantic_entropy"]) for r in rows if r.get("split") == "train"
                    and r.get("semantic_entropy") is not None and math.isfinite(float(r["semantic_entropy"])))
    if not values:
        raise ValueError("No finite train entropy available")
    n = len(values)
    total, total2 = sum(values), sum(v*v for v in values)
    left_sum = left_sq = 0.0
    best_sse = math.inf
    best_cut = None
    for i in range(1, n):
        v = values[i-1]
        left_sum += v
        left_sq += v*v
        if values[i-1] == values[i]:
            continue
        right_sum, right_sq = total - left_sum, total2 - left_sq
        sse = (left_sq - left_sum*left_sum/i +
               right_sq - right_sum*right_sum/(n-i))
        if sse < best_sse - 1e-12:
            best_sse = sse
            best_cut = i
    threshold = ((values[best_cut-1] + values[best_cut]) / 2 if best_cut else values[0])
    return {"threshold": threshold, "method": "min_within_group_squared_error_training_only",
            "train_splits": ["train"], "train_n": n, "train_n_distinct": len(set(values)),
            "degenerate": best_cut is None, "within_group_sse": (best_sse if best_cut else 0.0),
            "high_if": "entropy > threshold", "note": "Ties are low; no val/test used"}


def apply_labels(rows: list[dict], config: dict) -> list[dict]:
    threshold = float(config["threshold"])
    if not math.isfinite(threshold):
        raise ValueError("Invalid threshold")
    output = []
    for row in rows:
        entropy = row.get("semantic_entropy")
        if entropy is None:
            output.append({**row, "se_label": None})
        else:
            output.append({**row, "se_label": "high" if entropy > threshold else "low"})
    return output


def combine_result_files(cores: list[dict], semantic: list[dict]) -> list[dict]:
    ci, si = as_index(cores), as_index(semantic)
    ensure_same_ids(ci, si, "semantic")
    result = []
    for k, row in ci.items():
        sr = si[k]
        if row.get("dataset") != sr.get("dataset") or row.get("split") != sr.get("split"):
            raise ValueError(f"{k}: conflicting dataset/split across stage files")
        semantic_failure = sr.get("failure")
        combined = {**row, **{name: val for name, val in sr.items()
                              if name not in ("id", "dataset", "split", "failure")}}
        if semantic_failure is not None:
            combined["failure"] = combined.get("failure") or semantic_failure
            combined["semantic_failure"] = semantic_failure
        result.append(combined)
    return result


def export_labels(rows: list[dict], output_dir: str, split_dir: str | None = None) -> list[str]:
    """Write only stage-2 label fields, split into team-required paths."""
    required = ["id", "answer_span", "extracted_answer", "correct", "correct_method",
                "cluster_ids", "semantic_entropy", "se_label", "failure"]
    groups = {}
    for row in rows:
        key = (row.get("dataset"), row.get("split"))
        if key[0] not in DATASETS or key[1] not in {"train", "val", "test"}:
            raise ValueError(f"Invalid dataset/split {key}")
        missing = [f for f in required if f not in row]
        if missing:
            raise ValueError(f"{row.get('id')}: missing stage 2 fields {missing}")
        if row["correct"] is None and not row.get("failure"):
            raise ValueError(f"{row['id']}: null correct without failure")
        if row["answer_span"] is None and not row.get("failure"):
            raise ValueError(f"{row['id']}: null answer_span without failure")
        if row["semantic_entropy"] is None and not row.get("failure"):
            raise ValueError(f"{row['id']}: null semantic_entropy without failure")
        if row["se_label"] is None and not row.get("failure"):
            raise ValueError(f"{row['id']}: null se_label without failure")
        if row["cluster_ids"] is not None and (len(row["cluster_ids"]) != 10 or
                                                any(type(v) is not int or v < 0 for v in row["cluster_ids"])):
            raise ValueError(f"{row['id']}: cluster_ids must hold exactly 10 nonnegative ints")
        groups.setdefault(key, []).append({f: row[f] for f in required})
    paths = []
    for (dataset, split), items in sorted(groups.items()):
        if split_dir:
            split_path = Path(split_dir) / f"{dataset}_{split}.json"
            with split_path.open(encoding="utf-8") as f:
                allowed = json.load(f)
            if not isinstance(allowed, list) or len(set(allowed)) != len(allowed):
                raise ValueError(f"{split_path}: invalid split IDs")
            actual = [r["id"] for r in items]
            if set(allowed) != set(actual) or len(allowed) != len(actual):
                raise ValueError(f"{dataset}_{split}: ids/count mismatch with {split_path}")
        path = str(Path(output_dir) / f"{dataset}_{split}.jsonl")
        if Path(path).exists():
            raise FileExistsError(f"Refusing overwrite: {path}")
        paths.append(path)
    for (dataset, split), items in sorted(groups.items()):
        dump_jsonl(str(Path(output_dir) / f"{dataset}_{split}.jsonl"), items)
    return paths


def risk_metrics(rows: list[dict], score_name: str, higher_is_risk: bool = False) -> dict:
    used = [r for r in rows if r.get("correct") in (0, 1) and
            isinstance(r.get(score_name), (float, int)) and math.isfinite(r[score_name])]
    y = [1 - int(r["correct"]) for r in used]
    scores = [r[score_name] if higher_is_risk else -r[score_name] for r in used]  # lower logprob => higher error risk
    result = {"n": len(y), "incorrect_n": sum(y), "incorrect_rate": (sum(y)/len(y) if y else None)}
    if not y or len(set(y)) != 2:
        return {**result, "auroc": None, "auprc": None, "reason": "both classes required"}
    from sklearn.metrics import roc_auc_score, average_precision_score
    return {**result, "auroc": float(roc_auc_score(y, scores)),
            "auprc": float(average_precision_score(y, scores))}


def make_audit(rows: list[dict], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    good = [r for r in rows if r.get("correct") == 1]
    bad = [r for r in rows if r.get("correct") == 0]
    rng.shuffle(good)
    rng.shuffle(bad)
    n_good = min(len(good), n // 2)
    n_bad = min(len(bad), n // 2)
    chosen = good[:n_good] + bad[:n_bad]
    selected_ids = {str(r["id"]) for r in chosen}
    extra = [r for r in rows if str(r["id"]) not in selected_ids]
    rng.shuffle(extra)
    chosen.extend(extra[:max(0, n - len(chosen))])
    rng.shuffle(chosen)
    result = []
    for r in chosen:
        result.append({
            "id": r.get("id"), "dataset": r.get("dataset"), "split": r.get("split"),
            "question": r.get("question"), "gold_answers": json.dumps(r.get("gold_answers"), ensure_ascii=False),
            "greedy_response": r.get("greedy_response"), "extracted_answer": r.get("extracted_answer"),
            "answer_span": json.dumps(r.get("answer_span")),
            "auto_correct": r.get("correct"), "answer_span_status": r.get("answer_span_status"),
            "semantic_entropy": r.get("semantic_entropy"), "se_label": r.get("se_label"),
            "cluster_representatives": json.dumps(r.get("cluster_representatives"), ensure_ascii=False),
            "cluster_sizes": json.dumps(r.get("cluster_sizes")),
            "sample_clusters": json.dumps(r.get("sample_clusters")),
            "cluster_ids": json.dumps(r.get("cluster_ids")),
            "failure": r.get("failure"), "correct_method": r.get("correct_method"),
            "manual_extraction_ok": "", "manual_span_ok": "", "manual_correct": "",
            "manual_cluster_ok": "", "notes": "",
        })
    return result


def cmd_join(args):
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    generated = load_jsonl(args.generated)
    if args.strict_schema:
        validate_generation_contract(generated)
        # A final </s> in greedy_token_ids is allowed (repo SCHEMA.md); spans never include it.
    rows = join_stages(generated, load_jsonl(args.extracted),
                       load_jsonl(args.correctness), tokenizer=tokenizer,
                       exact_span_validation=args.strict_schema)
    dump_jsonl(args.output, rows)
    print(f"Wrote {len(rows)} core labels to {args.output}; token-aligned: {sum(r['answer_span'] is not None for r in rows)}")


def cmd_entropy(args):
    judge = ExactOnlyNLI() if args.engine == "exact" else DebertaNLI(args.model)
    generated = load_jsonl(args.generated)
    if args.strict_schema:
        validate_generation_contract(generated)
    rows = entropy_rows(generated, judge, mode=args.equivalence_mode)
    dump_jsonl(args.output, rows)
    print(f"Wrote {len(rows)} semantic-entropy records to {args.output} using {args.engine}")
    if args.engine == "exact":
        print("WARNING: exact engine is ONLY a smoke test. Do not publish as DeBERTa results.")


def cmd_fit_threshold(args):
    config = fit_threshold(load_many_jsonl(args.entropy), set(args.train_splits.split(",")))
    target = Path(args.output)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(f"Training-only entropy threshold = {config['threshold']:.5f}, n={config['train_n']}")


def cmd_apply_labels(args):
    with open(args.threshold, encoding="utf-8") as f:
        config = json.load(f)
    dump_jsonl(args.output, apply_labels(load_jsonl(args.entropy), config))
    print(f"Wrote entropy class labels to {args.output}")


def cmd_combine(args):
    result = combine_result_files(load_jsonl(args.core), load_jsonl(args.semantic))
    dump_jsonl(args.output, result)
    print(f"Wrote {len(result)} combined records to {args.output}")


def cmd_export_labels(args):
    paths = export_labels(load_many_jsonl(args.input), args.output_dir, args.split_dir)
    print(f"Wrote {len(paths)} schema-conformant stage 2 label files:")
    for path in paths:
        print(" ", path)


def cmd_evaluate(args):
    rows = load_jsonl(args.input)
    scores = ["min_logprob_response", "mean_logprob_response", "min_logprob_answer", "mean_logprob_answer"]
    by_dataset = sorted(set((str(r.get("dataset")), str(r.get("split"))) for r in rows))
    result = {"overall": {**{key: risk_metrics(rows, key) for key in scores},
                          "semantic_entropy": risk_metrics(rows, "semantic_entropy", higher_is_risk=True)},
              "by_dataset_split": {
                  f"{d}/{s}": {**{key: risk_metrics([r for r in rows if str(r.get('dataset')) == d and str(r.get('split')) == s], key) for key in scores},
                                "semantic_entropy": risk_metrics([r for r in rows if str(r.get('dataset')) == d and str(r.get('split')) == s], "semantic_entropy", higher_is_risk=True)}
                  for d, s in by_dataset}}
    path = Path(args.output)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result["overall"], indent=2))


def cmd_audit(args):
    rows = make_audit(load_jsonl(args.input), args.n, args.seed)
    path = Path(args.output)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys())) if rows else None
        if writer:
            writer.writeheader()
            writer.writerows(rows)
    print(f"Wrote {len(rows)} rows for human checking: {args.output}")


def cmd_audit_report(args):
    with open(args.input, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    checked = [r for r in rows if r.get("manual_correct") in ("0", "1") and r.get("auto_correct") in ("0", "1")]
    agree = sum(r["manual_correct"] == r["auto_correct"] for r in checked)
    result = {"audited": len(checked), "agreement": agree / len(checked) if checked else None,
              "disagreements": [{"id": r["id"], "auto_correct": r["auto_correct"],
                                 "manual_correct": r["manual_correct"], "notes": r["notes"]}
                                for r in checked if r["manual_correct"] != r["auto_correct"]],
              "manual_extraction_failures": [r["id"] for r in rows if r.get("manual_extraction_ok") == "0"],
              "manual_span_failures": [r["id"] for r in rows if r.get("manual_span_ok") == "0"],
              "manual_clustering_failures": [r["id"] for r in rows if r.get("manual_cluster_ok") == "0"]}
    path = Path(args.output)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Audit agreement: {agree}/{len(checked)}; wrote {args.output}")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("join", help="join generation and two LLM-prompt judging outputs")
    p.add_argument("--generated", required=True)
    p.add_argument("--extracted", required=True)
    p.add_argument("--correctness", required=True)
    p.add_argument("--tokenizer", default=None, help="e.g. mistralai/Mistral-7B-Instruct-v0.2")
    p.add_argument("--strict-schema", action="store_true", help="validate generation and exact decoded span")
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_join)
    p = subs.add_parser("entropy", help="NLI clustering and discrete semantic entropy")
    p.add_argument("--generated", required=True)
    p.add_argument("--engine", choices=["deberta", "exact"], default="deberta")
    p.add_argument("--model", default="cross-encoder/nli-deberta-v3-base")
    p.add_argument("--equivalence-mode", choices=["strict", "non_defeating"], default="strict")
    p.add_argument("--strict-schema", action="store_true")
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_entropy)
    p = subs.add_parser("fit-threshold", help="calibrate median entropy threshold from TRAIN ONLY")
    p.add_argument("--entropy", required=True, nargs="+", help="all training entropy JSONLs (not val/test)")
    p.add_argument("--train-splits", default="train")
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_fit_threshold)
    p = subs.add_parser("apply-labels", help="apply frozen entropy threshold to all splits")
    p.add_argument("--entropy", required=True)
    p.add_argument("--threshold", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_apply_labels)
    p = subs.add_parser("combine", help="join core and entropy labels by id")
    p.add_argument("--core", required=True)
    p.add_argument("--semantic", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_combine)
    p = subs.add_parser("export-labels", help="write strict stage-2 schema JSONLs by dataset/split")
    p.add_argument("--input", nargs="+", required=True)
    p.add_argument("--output-dir", default="outputs/labels")
    p.add_argument("--split-dir", default=None, help="optional data/splits/ with fixed id lists")
    p.set_defaults(func=cmd_export_labels)
    p = subs.add_parser("evaluate", help="AUROC/AUPRC logprob baselines (positive = incorrect)")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_evaluate)
    p = subs.add_parser("audit", help="create human-labeling CSV for random examples")
    p.add_argument("--input", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_audit)
    p = subs.add_parser("audit-report", help="agreement and failures after human checks")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_audit_report)
    return parser


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
