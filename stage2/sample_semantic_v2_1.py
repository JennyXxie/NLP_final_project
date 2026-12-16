#!/usr/bin/env python3
"""Pilot and full-split tools for question-conditioned sampled-answer clustering.

Usage (Colab):
  python sample_semantic_v2.py extract --generated /content/triviaqa_train.jsonl --runner /content/judge_prompt_runner_v3.py --out /content/sample_answers_v2.jsonl
  python sample_semantic_v2.py cluster --input /content/sample_answers_v2.jsonl --out /content/semantic_entropy_v2.jsonl --review /content/semantic_clusters_review_v2.csv
  python sample_semantic_v2.py threshold --entropy /content/semantic_entropy_v2.jsonl --labels /content/outputs/labels_pilot/triviaqa_train_pilot50.jsonl --outdir /content/outputs/labels_pilot/v2

Data stays separate from Natalie's original generations. Threshold from 50 training
examples is PILOT ONLY; re-fit with all 3,600 training records later.
"""
from __future__ import annotations
import argparse
import csv
import importlib.util
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

DEFAULT_MODEL = 'mistralai/Mistral-7B-Instruct-v0.2'


def read_jsonl(path):
    result, seen = [], set()
    with Path(path).open(encoding='utf-8') as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            x = json.loads(line)
            if not isinstance(x, dict) or not isinstance(x.get('id'), str) or x['id'] in seen:
                raise ValueError(f'{path}:{lineno}: missing or duplicate id')
            seen.add(x['id'])
            result.append(x)
    return result


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def load_runner(path):
    spec = importlib.util.spec_from_file_location('judge_runner_compatible_v3', str(path))
    if spec is None or spec.loader is None:
        raise FileNotFoundError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    for name in ('LocalMistralBackend', 'EXTRACTION_TEMPLATE', 'validate_extraction',
                 'extraction_retry_prompt', 'should_retry_for_brevity'):
        if not hasattr(module, name):
            raise RuntimeError('Incompatible judge runner: missing ' + name)
    return module


def fast_simple_answer(response):
    """Only simple, short responses. More complex responses go to the judge."""
    s = response.strip()
    if not s or '\n' in s or len(s) > 80:
        return None
    if re.search(r'\b(i (?:do not|don\'t) know|not sure|no answer|cannot answer)\b', s, re.I):
        return None
    if re.search(r'\b(or|however|but|because|rather|though|actually|was|were|won|is|are|contains|started|did)\b', s, re.I):
        return None
    if re.search(r'[.!?;]', s.rstrip('.')):
        return None
    if len(s.split()) > 6 or s.endswith('...'):
        return None
    # Preserve an exact contiguous substring of the original response.
    if s[0] in ('"', "'") and s[-1] == s[0] and len(s) > 2:
        return s[1:-1]
    return s.rstrip('.') if s.endswith('.') else s


def extract_all(args):
    rows = read_jsonl(args.generated)
    rows = rows[:args.limit] if args.limit else rows
    for row in rows:
        if len(row.get('samples', [])) != 10:
            raise ValueError(f"{row['id']}: expected exactly 10 samples")
        if row.get('split') != 'train' and args.train_only:
            raise ValueError('train-only request includes a non-train record')
    # Guard against silently reusing a previous file after Natalie regenerates
    # a question or modifies any of its 10 sampled responses.
    previous = read_jsonl(args.out) if args.resume and Path(args.out).exists() else []
    already = {x['id']: x for x in previous}
    input_by_id = {r['id']: r for r in rows}
    for rid, saved in already.items():
        if rid not in input_by_id:
            raise ValueError(f'{rid}: --resume output ID is absent from current input (or beyond --limit)')
        current = input_by_id[rid]
        if (saved.get('question') != current.get('question') or
            saved.get('dataset') != current.get('dataset') or
            saved.get('split') != current.get('split') or
            [s.get('text') for s in saved.get('samples', [])] !=
            [s.get('text') for s in current.get('samples', [])]):
            raise ValueError(f'{rid}: --resume data changed; use a fresh --out path, not stale outputs')
    if Path(args.out).exists() and not args.resume:
        raise FileExistsError('Output exists; specify another --out, or --resume')
    if not rows:
        raise ValueError('No rows')

    runner = load_runner(args.runner)
    model = getattr(args, 'backend_obj', None)  # vllm batch backend, set in main()
    cache = {}
    processed = len(already)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('a' if args.resume else 'w', encoding='utf-8') as stream:
        for i, row in enumerate(rows, 1):
            rid = row['id']
            if rid in already:
                continue
            results = []
            for ix, sample in enumerate(row['samples']):
                raw_text = sample['text']
                if not isinstance(raw_text, str):
                    raise ValueError(f'{rid}: invalid samples[{ix}].text')
                key = (row['question'], raw_text)
                if key in cache:
                    results.append(dict(cache[key]))
                    continue
                out_item = {'text': raw_text, 'answer': None, 'failure': None, 'source': None}
                simple = fast_simple_answer(raw_text)
                if simple is not None and simple in raw_text:
                    out_item.update(answer=simple, source='short_answer_heuristic')
                elif not raw_text.strip():
                    out_item.update(failure='no_answer', source='empty_sample')
                else:
                    if model is None:
                        print('Loading Mistral on GPU for sampled-answer extraction...', flush=True)
                        model = runner.LocalMistralBackend(args.model)
                    prompt = runner.EXTRACTION_TEMPLATE.format(question=row['question'], greedy_response=raw_text)
                    initial = model(prompt, 170)
                    answer, err = runner.validate_extraction(initial, raw_text)
                    out_item['source'] = 'mistral'
                    out_item['raw_output'] = initial
                    if err in ('extraction_unparseable', 'extraction_not_exact_substring', 'extraction_invalid_schema') or (answer is not None and runner.should_retry_for_brevity(answer)):
                        retry = model(runner.extraction_retry_prompt(row['question'], raw_text, initial, err or 'overlong'), 120)
                        retry_answer, retry_err = runner.validate_extraction(retry, raw_text)
                        out_item['retry_output'] = retry
                        if retry_err is None and (err is not None or len(retry_answer) < len(answer)):
                            answer, err = retry_answer, None
                    out_item['answer'] = answer
                    out_item['failure'] = err
                    if answer is not None and runner.should_retry_for_brevity(answer):
                        out_item['review_warning'] = 'answer_may_be_overlong'
                results.append(out_item)
                cache[key] = out_item
            record = {'id': rid, 'dataset': row.get('dataset'), 'split': row.get('split'),
                      'question': row['question'], 'samples': results}
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            processed += 1
            failures = sum(x['failure'] not in (None, 'extraction_no_answer', 'no_answer') for x in results)
            print(f'[{i}/{len(rows)}] {rid}: {len(results)} samples, {failures} parse/extract issues', flush=True)
    print(json.dumps({'processed_total': processed, 'output': str(out)}, indent=2))


def normalize_answer(answer):
    s = unicodedata.normalize('NFKC', answer).casefold().strip()
    s = re.sub(r'^[\s\"“”\'‘’]+|[\s\"“”\'‘’]+$', '', s)
    s = re.sub(r'[\s.!?]+$', '', s)
    return re.sub(r'\s+', ' ', s)


def entropy(cluster_ids):
    counts = Counter(cluster_ids)
    n = len(cluster_ids)
    return 0.0 if n == 0 else max(0.0, -sum((k/n) * math.log(k/n) for k in counts.values()))


def cluster_all(args, entailment_callable=None):
    rows = read_jsonl(args.input)
    if entailment_callable is None:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        print('Loading DeBERTa MNLI for clustering...', flush=True)
        tk = AutoTokenizer.from_pretrained(args.nli_model)
        nli = AutoModelForSequenceClassification.from_pretrained(args.nli_model)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        nli.to(device).eval()
        ent_labels = [int(k) for k, v in nli.config.id2label.items() if v.upper() == 'ENTAILMENT']
        if len(ent_labels) != 1:
            raise RuntimeError('Unable to detect entailment index')
        ent_index = ent_labels[0]
        cache = {}

        def entails(question, a, b):
            if normalize_answer(a) == normalize_answer(b):
                return True
            key = (question, a, b)
            if key not in cache:
                tokens = tk(f'Question: {question}\nAnswer: {a}',
                            f'Question: {question}\nAnswer: {b}',
                            return_tensors='pt', truncation=True, max_length=256).to(device)
                with torch.inference_mode():
                    predicted = nli(**tokens).logits.argmax(-1).item()
                cache[key] = predicted == ent_index
            return cache[key]
    else:
        entails = entailment_callable

    output, audit = [], []
    for i, row in enumerate(rows, 1):
        samples = row['samples']
        if len(samples) != 10:
            raise ValueError(f"{row['id']}: expected exactly 10 samples")
        grouped_answers = []
        ids = []
        errors = []
        for j, sample in enumerate(samples):
            answer = sample.get('answer')
            err = sample.get('failure')
            if err not in (None, 'extraction_no_answer', 'no_answer'):
                errors.append(f'{j}:{err}')
            # Abstention is a single explicit semantic group when parser says no answer.
            # For invalid outputs, assign distinct markers and mark entropy unusable.
            if answer is None:
                candidate = '__INVALID_'+str(j) if err not in ('extraction_no_answer', 'no_answer') else '__NO_ANSWER__'
            else:
                candidate = answer
            assigned = None
            for group_idx, members in enumerate(grouped_answers):
                if candidate.startswith('__') or members[0].startswith('__'):
                    same = (candidate == members[0])
                else:
                    same = (normalize_answer(candidate) == normalize_answer(members[0]) or
                            all(entails(row['question'], candidate, x) and entails(row['question'], x, candidate) for x in members))
                if same:
                    assigned = group_idx
                    break
            if assigned is None:
                assigned = len(grouped_answers)
                grouped_answers.append([])
            grouped_answers[assigned].append(candidate)
            ids.append(assigned)
            audit.append({'id': row['id'], 'sample_index': j, 'sample_text': sample.get('text', ''),
                          'extracted_answer': answer, 'cluster_id': assigned,
                          'extraction_failure': err or '', 'source': sample.get('source', ''),
                          'warning': sample.get('review_warning', '')})
        output.append({'id': row['id'], 'cluster_ids': ids,
                       'semantic_entropy': (entropy(ids) if not errors else None),
                       'failure': ('sample_extraction_failed' if errors else None),
                       'num_clusters': len(grouped_answers)})
        if i % 10 == 0:
            print(f'Clustered {i}/{len(rows)}', flush=True)
    write_jsonl(args.out, output)
    if args.review:
        review_path = Path(args.review)
        review_path.parent.mkdir(parents=True, exist_ok=True)
        with review_path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(audit[0]) if audit else
                                    ['id','sample_index','sample_text','extracted_answer','cluster_id','extraction_failure','source','warning'])
            writer.writeheader()
            writer.writerows(audit)
    print(f"Records: {len(output)}; complete: {sum(x['semantic_entropy'] is not None for x in output)}; output: {args.out}")


def optimal_two_bin_threshold(values):
    """Find midpoint threshold minimizing within-bin SSE, both groups nonempty."""
    v = sorted(float(x) for x in values)
    if len(v) < 2 or v[0] == v[-1]:
        return None
    uniq = sorted(set(v))
    best = (float('inf'), None)
    for a,b in zip(uniq, uniq[1:]):
        threshold = (a+b)/2
        low = [x for x in v if x <= threshold]
        high = [x for x in v if x > threshold]
        if not low or not high:
            continue
        m1, m2 = sum(low)/len(low), sum(high)/len(high)
        sse = sum((x-m1)**2 for x in low) + sum((x-m2)**2 for x in high)
        if sse < best[0]:
            best = (sse, threshold)
    return best[1]


def fit_threshold_and_merge(args):
    ent = read_jsonl(args.entropy)
    original_labels = read_jsonl(args.labels)
    labels_by_id = {x['id']: x for x in original_labels}
    ent_by_id = {x['id']: x for x in ent}
    if set(labels_by_id) != set(ent_by_id):
        raise ValueError('Label and entropy IDs must match exactly')
    if any(row['split'] != 'train' for row in original_labels):
        raise ValueError('Pilot threshold may only be fitted from train rows!')
    fit_values = [r['semantic_entropy'] for r in ent if r.get('semantic_entropy') is not None]
    cutoff = optimal_two_bin_threshold(fit_values)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    meta = {'threshold': cutoff, 'scope': 'PILOT ONLY', 'fit_split': 'train',
            'method': '1D two-group within-cluster SSE minimization',
            'n_fit': len(fit_values), 'warning': 'Do not use this pilot threshold for final val/test or full training'}
    (outdir/'se_threshold_PILOT.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    merged = []
    for row in original_labels:
        e = ent_by_id[row['id']]
        updated = dict(row)
        updated['cluster_ids'] = e['cluster_ids']
        updated['semantic_entropy'] = e.get('semantic_entropy')
        updated['se_label'] = (None if cutoff is None or e.get('semantic_entropy') is None else
                               'high' if e['semantic_entropy'] > cutoff else 'low')
        if e.get('failure'):
            updated['failure'] = ';'.join(x for x in [row.get('failure'), e['failure']] if x)
        merged.append(updated)
    outfile = outdir / 'triviaqa_train_pilot50_v2.jsonl'
    write_jsonl(outfile, merged)
    print(json.dumps({'pilot_threshold': cutoff, 'fitted_train_records': len(fit_values),
                      'high': sum(x['se_label']=='high' for x in merged),
                      'low': sum(x['se_label']=='low' for x in merged),
                      'null': sum(x['se_label'] is None for x in merged),
                      'output': str(outfile)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('extract', help='Extract core answer from 10 sampled responses per question')
    p.add_argument('--generated', required=True)
    p.add_argument('--runner', default='/content/judge_prompt_runner_v3.py')
    p.add_argument('--model', default=DEFAULT_MODEL)
    p.add_argument('--out', default='/content/sample_answers_v2.jsonl')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--limit', type=int, default=0, help='Number of first questions to process; 0=all')
    p.add_argument('--train-only', action='store_true')
    p.add_argument('--backend', choices=['local', 'vllm'], default='local')
    p.add_argument('--tensor-parallel-size', type=int, default=1)
    p = sub.add_parser('cluster', help='Group extracted answers by mutual entailment')
    p.add_argument('--input', default='/content/sample_answers_v2.jsonl')
    p.add_argument('--out', default='/content/semantic_entropy_v2.jsonl')
    p.add_argument('--review', default='/content/semantic_clusters_review_v2.csv')
    p.add_argument('--nli-model', default='microsoft/deberta-large-mnli')
    p = sub.add_parser('threshold', help='Fit PROVISIONAL train-pilot 2-group SSE split')
    p.add_argument('--entropy', default='/content/semantic_entropy_v2.jsonl')
    p.add_argument('--labels', default='/content/outputs/labels_pilot/triviaqa_train_pilot50.jsonl')
    p.add_argument('--outdir', default='/content/outputs/labels_pilot/v2')
    args = parser.parse_args()
    if args.cmd == 'extract' and args.backend == 'vllm':
        import copy, tempfile
        runner = load_runner(args.runner)
        backend = runner.VllmBatchBackend(args.model, Path(args.out).with_suffix('.vllm_cache.jsonl'),
                                          tensor_parallel_size=args.tensor_parallel_size)
        def run(dry):
            a = copy.copy(args); a.backend_obj = backend
            if dry:
                with tempfile.TemporaryDirectory() as tmp:
                    a.out, a.resume = str(Path(tmp) / 'dry.jsonl'), False
                    return extract_all(a)
            return extract_all(a)
        runner.run_batched(run, backend)
    elif args.cmd == 'extract':
        extract_all(args)
    elif args.cmd == 'cluster':
        cluster_all(args)
    elif args.cmd == 'threshold':
        fit_threshold_and_merge(args)

if __name__ == '__main__':
    main()
