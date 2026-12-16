#!/usr/bin/env python3
"""SCHEMA 1.0 readiness checks and pooled train-threshold label export.

No GPU/HF dependency. Does NOT generate model answers or silently modify generation IDs.
"""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import json
import math
import sys

EXPECTED = {'triviaqa': {'train':1200,'val':300,'test':300},
            'nq_open': {'train':1200,'val':300,'test':300},        # repo dataset names (data/splits, ids, files)
            'web_questions': {'train':1200,'val':300,'test':300},
            'popqa': {'test':500},
            'gsm8k': {'test':500}}
FIELDS = ('id','answer_span','extracted_answer','correct','correct_method',
          'cluster_ids','semantic_entropy','se_label','failure')


def load_jsonl(path):
    result, seen = [], set()
    with open(path, encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try: r = json.loads(line)
            except json.JSONDecodeError as ex:
                raise ValueError(f'{path}:{line_no}: invalid JSON: {ex}') from ex
            if not isinstance(r, dict) or not isinstance(r.get('id'), str) or not r['id']:
                raise ValueError(f'{path}:{line_no}: missing/invalid id')
            if r['id'] in seen:
                raise ValueError(f'{path}:{line_no}: duplicate id {r["id"]}')
            seen.add(r['id']); result.append(r)
    return result


def index(rows): return {r['id']:r for r in rows}


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n',encoding='utf-8')


def save_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')


def h(ids):
    n = len(ids)
    if n == 0: return None
    return -sum((k/n)*math.log(k/n) for k in Counter(ids).values())


def threshold_sse(values):
    uniq = sorted(set(float(x) for x in values))
    if len(uniq) < 2: return None
    data = sorted(float(x) for x in values)
    best, cutoff = float('inf'), None
    for a, b in zip(uniq, uniq[1:]):
        t = (a+b)/2
        low = [x for x in data if x <= t]
        high = [x for x in data if x > t]
        mean_lo, mean_hi = sum(low)/len(low), sum(high)/len(high)
        sse = sum((x-mean_lo)**2 for x in low)+sum((x-mean_hi)**2 for x in high)
        if sse < best: best, cutoff = sse, t
    return cutoff


class Report:
    def __init__(self):
        self.errors = []; self.warnings = []; self.stats = {}
    def err(self, msg): self.errors.append(msg)
    def warn(self, msg): self.warnings.append(msg)
    def result(self): return {'ready_under_schema':not self.errors,'errors':self.errors,
                              'warnings':self.warnings,'stats':self.stats}


def audit_data(generated, samples=None, entropy=None, labels=None, split_ids=None, full=False, tokenizer_model=None):
    report = Report()
    tokenizer = None
    if tokenizer_model:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_model)
    gen = load_jsonl(generated); gmap = index(gen)
    report.stats['generation_records'] = len(gen)
    report.stats['greedy_eos_trailing'] = 0
    report.stats['no_prompt_token_ids'] = 0
    report.stats['answer_span_null'] = 0
    report.stats['sample_extract_failures'] = 0
    report.stats['semantic_entropy_null'] = 0
    report.stats['correct_null'] = 0
    report.stats['decoded_span_mismatch'] = 0
    dsplits = Counter()
    for g in gen:
        rid = g['id']; ds = g.get('dataset'); sp = g.get('split')
        dsplits[(ds,sp)] += 1
        if sp not in EXPECTED.get(ds, {}):
            report.err(f'{rid}: invalid dataset/split {ds!r}/{sp!r}')
        for k in ('question','gold_answers','prompt_token_ids','greedy_response',
                  'greedy_token_ids','greedy_token_logprobs','samples','gen_config'):
            if k not in g: report.err(f'{rid}: missing generation field {k}')
        if not isinstance(g.get('question'), str): report.err(f'{rid}: invalid question')
        if not isinstance(g.get('greedy_response'), str): report.err(f'{rid}: invalid greedy_response')
        if not isinstance(g.get('gold_answers'),list) or not all(isinstance(v,str) for v in g['gold_answers']):
            report.err(f'{rid}: gold_answers must be list[str]')
        if not isinstance(g.get('prompt_token_ids'),list) or not all(type(x) is int for x in g['prompt_token_ids']):
            report.stats['no_prompt_token_ids'] += 1
            report.err(f'{rid}: prompt_token_ids invalid')
        tok = g.get('greedy_token_ids')
        lp = g.get('greedy_token_logprobs')
        if not isinstance(tok,list) or not all(type(x) is int for x in tok):
            report.err(f'{rid}: greedy_token_ids invalid'); tok=[]
        if not isinstance(lp,list) or len(lp)!=len(tok) or not all(type(x) in (float,int) and math.isfinite(x) for x in lp):
            report.err(f'{rid}: greedy_token_logprobs invalid or unaligned')
        if tok and tok[-1] == 2: report.stats['greedy_eos_trailing'] += 1
        ss=g.get('samples')
        if not isinstance(ss,list) or len(ss)!=10:
            report.err(f'{rid}: samples length must be 10')
        else:
            for j,s in enumerate(ss):
                if not isinstance(s,dict) or not isinstance(s.get('text'),str) or not isinstance(s.get('total_logprob'),(float,int)):
                    report.err(f'{rid}: sample {j} must contain text and numeric total_logprob')
        if not isinstance(g.get('gen_config'),dict): report.err(f'{rid}: gen_config must be dict')
    report.stats['dataset_splits'] = {f'{a}_{b}':n for (a,b),n in sorted(dsplits.items())}
    # Repo SCHEMA.md (main): greedy_token_ids keep the final </s> (id 2) when the model stopped by itself,
    # with a matching log-prob. Answer spans index tokens before it, so it is counted, not rejected.
    if len(dsplits) > 1: report.err('One generation file contains multiple dataset/split combinations')
    if full:
        for (ds,sp),count in dsplits.items():
            want=EXPECTED.get(ds,{}).get(sp)
            if want is not None and count!=want: report.err(f'{ds}_{sp}: expected {want} records but found {count}')
    if split_ids:
        wanted=json.loads(Path(split_ids).read_text(encoding='utf-8'))
        if isinstance(wanted,dict) and isinstance(wanted.get('items'),list):  # repo format: {"items": [{"id": ...}, ...]}
            wanted=[it.get('id') if isinstance(it,dict) else it for it in wanted['items']]
        if not isinstance(wanted,list) or len(wanted)!=len(set(wanted)):
            report.err('Invalid split IDs JSON (must be unique list)')
        elif set(wanted)!=set(gmap): report.err(f'Split ID mismatch: missing {len(set(wanted)-set(gmap))}, unexpected {len(set(gmap)-set(wanted))}')
    for path, what in ((samples,'sample_answers'),(entropy,'entropy'),(labels,'labels')):
        if not path: continue
        rows=load_jsonl(path); d=index(rows)
        report.stats[f'{what}_records']=len(rows)
        if set(d)!=set(gmap):
            report.err(f'{what} ID mismatch: missing={len(set(gmap)-set(d))}, unexpected={len(set(d)-set(gmap))}')
        for rid,r in d.items():
            if rid not in gmap: continue
            genrow=gmap[rid]
            if what=='sample_answers':
                if r.get('question') != genrow.get('question'):
                    report.err(f'{rid}: sample-answer question mismatch; stale --resume?')
                ss=r.get('samples')
                if not isinstance(ss,list) or len(ss)!=10:
                    report.err(f'{rid}: sample answer list not length 10'); continue
                for j,(raw,parsed) in enumerate(zip(genrow.get('samples',[]),ss)):
                    if parsed.get('text')!=raw.get('text'):
                        report.err(f'{rid}: sample {j} text differs from generation; stale --resume?')
                    ans=parsed.get('answer'); fail=parsed.get('failure')
                    if ans is not None and (not isinstance(ans,str) or ans not in parsed.get('text','')):
                        report.err(f'{rid}: sample {j} answer not exact substring')
                    if ans is None and fail not in ('no_answer','extraction_no_answer'):
                        report.stats['sample_extract_failures'] += 1
            elif what=='entropy':
                ids=r.get('cluster_ids'); val=r.get('semantic_entropy')
                if not isinstance(ids,list) or len(ids)!=10 or not all(type(x) is int and x>=0 for x in ids):
                    report.err(f'{rid}: entropy cluster_ids invalid')
                if val is None:
                    report.stats['semantic_entropy_null']+=1
                    if not r.get('failure'): report.err(f'{rid}: null semantic entropy without failure')
                elif not isinstance(val,(int,float)) or not math.isfinite(val): report.err(f'{rid}: semantic entropy invalid')
                elif isinstance(ids,list) and len(ids)==10 and abs(h(ids)-val)>1e-5:
                    report.err(f'{rid}: entropy does not match cluster frequency counts')
            else:
                missing=[key for key in FIELDS if key not in r]
                if missing: report.err(f'{rid}: missing label fields {missing}')
                if 'dataset' in r and r['dataset']!=genrow.get('dataset'): report.err(f'{rid}: label dataset mismatch')
                if 'split' in r and r['split']!=genrow.get('split'): report.err(f'{rid}: label split mismatch')
                if r.get('correct') not in (0,1,None): report.err(f'{rid}: invalid correctness')
                if r.get('correct') is None: report.stats['correct_null']+=1
                if r.get('correct_method') not in ('string_match','judge'):
                    report.err(f'{rid}: invalid correct_method')
                span=r.get('answer_span'); answer=r.get('extracted_answer')
                if span is not None:
                    if not (isinstance(span,list) and len(span)==2 and all(type(n) is int for n in span)
                            and 0<=span[0]<span[1]<=len(genrow.get('greedy_token_ids',[]))):
                        report.err(f'{rid}: invalid answer_span')
                    if not isinstance(answer,str): report.err(f'{rid}: span present but extracted_answer missing')
                    elif answer not in genrow.get('greedy_response',''):
                        report.err(f'{rid}: extracted_answer is not an exact substring of greedy_response')
                    elif tokenizer is not None and 0<=span[0]<span[1]<=len(genrow.get('greedy_token_ids',[])):
                        decoded = tokenizer.decode(genrow['greedy_token_ids'][span[0]:span[1]],
                                                   skip_special_tokens=True, clean_up_tokenization_spaces=False)
                        if decoded != answer:
                            report.stats['decoded_span_mismatch'] += 1
                            report.err(f'{rid}: decoded answer token span {decoded!r} != extracted_answer {answer!r}')
                elif answer is not None and not r.get('failure'):
                    report.err(f'{rid}: missing answer span without failure')
                if r.get('semantic_entropy') is None and r.get('se_label') is not None:
                    report.err(f'{rid}: se_label not null for null entropy')
                if r.get('se_label') not in ('low','high',None): report.err(f'{rid}: invalid se_label')
                if (r.get('correct') is None or r.get('semantic_entropy') is None or span is None) and not r.get('failure'):
                    report.err(f'{rid}: null field without failure reason')
    if entropy and labels:
        emap=index(load_jsonl(entropy)); lmap=index(load_jsonl(labels))
        mismatch=[rid for rid in set(emap)&set(lmap)
                  if emap[rid].get('cluster_ids')!=lmap[rid].get('cluster_ids')
                  or emap[rid].get('semantic_entropy')!=lmap[rid].get('semantic_entropy')]
        if mismatch:
            report.err(f'Labels and entropy files differ in {len(mismatch)} record(s). Example IDs: {mismatch[:5]}')
    if tokenizer is None:
        report.warn('Tokenizer decode of answer spans NOT verified; pass --tokenizer mistralai/Mistral-7B-Instruct-v0.2 to check.')
    report.warn('Semantic grouping quality and correctness judge quality require independent spot-checks.')
    if full and not report.errors: report.warn('Counts and structure passed; not a guarantee of model correctness.')
    return report.result()


def finalize(args):
    base=Path(args.base_labels_dir); ents=Path(args.entropy_dir); gens=Path(args.generations_dir)
    files=sorted(gens.glob('*.jsonl'))
    if not files: raise ValueError(f'No JSONL generation files found in {gens}')
    datasets={}; seen={}; all_train=[]; totals={}
    for gp in files:
        stem=gp.stem; cp=base/(stem+'.jsonl'); ep=ents/(stem+'.jsonl')
        if not cp.is_file() or not ep.is_file():
            raise ValueError(f'{stem}: missing base labels {cp} or entropy {ep}')
        grows=load_jsonl(gp); cr=index(load_jsonl(cp)); er=index(load_jsonl(ep))
        gm=index(grows)
        if set(gm)!=set(cr) or set(gm)!=set(er):
            raise ValueError(f'{stem}: inconsistent ID sets across generation/base labels/entropy')
        if not grows: raise ValueError(f'{stem}: empty generation file')
        ds=grows[0].get('dataset'); sp=grows[0].get('split')
        if f'{ds}_{sp}'!=stem: raise ValueError(f'{stem}: filename does not match metadata dataset/split {ds}_{sp}')
        if sp not in EXPECTED.get(ds,{}): raise ValueError(f'{stem}: unexpected dataset/split')
        if args.full and len(grows)!=EXPECTED[ds][sp]:
            raise ValueError(f'{stem}: expected {EXPECTED[ds][sp]}, found {len(grows)}')
        for g in grows:
            rid=g['id']
            if rid in seen: raise ValueError(f'{rid}: repeated across {seen[rid]} and {stem}')
            seen[rid]=stem
            if g.get('dataset')!=ds or g.get('split')!=sp: raise ValueError(f'{rid}: mixed metadata')
            e=er[rid]
            ids=e.get('cluster_ids'); v=e.get('semantic_entropy')
            if not isinstance(ids,list) or len(ids)!=10: raise ValueError(f'{rid}: cluster_ids not length 10')
            if v is not None and (not isinstance(v,(int,float)) or not math.isfinite(v) or abs(h(ids)-v)>1e-5):
                raise ValueError(f'{rid}: invalid semantic_entropy')
            if sp=='train' and v is not None: all_train.append(v)
        datasets[stem]=(grows,cr,er,ds,sp)
        totals[stem]=len(grows)
    required_train={'triviaqa_train','nq_open_train','web_questions_train'}
    if not args.pilot and not required_train.issubset(datasets):
        raise ValueError(f'Missing train splits needed for final threshold: {sorted(required_train-set(datasets))}')
    if args.full:
        # The 8 original files are required. The in-domain test files (triviaqa/nq_open/web_questions
        # _test, added Dec 2026) are labeled when present, so labeling need not wait for them.
        allowed={f'{d}_{s}' for d,ss in EXPECTED.items() for s in ss}
        optional={f'{d}_test' for d in ('triviaqa','nq_open','web_questions')}
        desired=allowed-optional
        if not desired<=set(datasets) or not set(datasets)<=allowed:
            raise ValueError(f'Full run needs the 8 core files (+ optional in-domain test): missing={sorted(desired-set(datasets))}, unexpected={sorted(set(datasets)-allowed)}')
    cutoff=threshold_sse(all_train)
    if cutoff is None: raise ValueError('No usable 2-bin threshold from training records')
    out=Path(args.output_dir)
    out.mkdir(parents=True,exist_ok=True)
    target_paths=[out/(stem+'.jsonl') for stem in datasets]
    target_paths.append(out/('se_threshold_PILOT.json' if args.pilot else 'se_threshold.json'))
    existing=[str(p) for p in target_paths if p.exists()]
    if existing and not args.overwrite: raise FileExistsError(f'Outputs already exist; use a new --output-dir: {existing[:3]}')
    counts=Counter()
    for stem,(grows,cr,er,ds,sp) in datasets.items():
        result=[]
        for g in grows:
            rid=g['id']; c=cr[rid]; e=er[rid]
            value=e.get('semantic_entropy')
            se_label=None if value is None else ('high' if value>cutoff else 'low')
            old_fails=[x.strip() for x in str(c.get('failure') or '').split(';') if x.strip()]
            old_fails=[x for x in old_fails if x!='sample_extraction_failed']
            if e.get('failure'): old_fails.extend(x.strip() for x in e['failure'].split(';') if x.strip())
            failure=';'.join(dict.fromkeys(old_fails)) or None
            r={'id':rid,'answer_span':c.get('answer_span'),
               'extracted_answer':c.get('extracted_answer'),
               'correct':c.get('correct'),'correct_method':c.get('correct_method'),
               'cluster_ids':e['cluster_ids'],'semantic_entropy':value,
               'se_label':se_label,'failure':failure}
            if r['correct_method'] not in ('string_match','judge'):
                raise ValueError(f'{rid}: missing valid correct_method')
            for f in ('answer_span','correct','semantic_entropy'):
                if r[f] is None and not r['failure']:
                    raise ValueError(f'{rid}: {f} null without failure reason')
            result.append(r)
            counts[se_label or 'null']+=1
        save_jsonl(out/(stem+'.jsonl'), result)
    meta={'threshold':cutoff,'method':'two-bin within-group SSE',
          'scope':'PILOT_ONLY' if args.pilot else 'FULL_TRAIN_ONLY',
          'fitted_on_splits':sorted(s for s in datasets if s.endswith('_train')),
          'fit_valid_records':len(all_train), 'counts':totals,
          'label_counts':dict(counts)}
    save_json(out/('se_threshold_PILOT.json' if args.pilot else 'se_threshold.json'),meta)
    print(json.dumps(meta,indent=2,ensure_ascii=False))
    print(f'Exported {len(datasets)} label file(s) to {out}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest='command',required=True)
    c=subs.add_parser('audit', help='Check one generated dataset split and optional related pipeline outputs')
    c.add_argument('--generated',required=True)
    c.add_argument('--samples')
    c.add_argument('--entropy')
    c.add_argument('--labels')
    c.add_argument('--split-ids',help='optional data/splits/{dataset}_{split}.json')
    c.add_argument('--full',action='store_true',help='expect full SCHEMA 1.0 split size')
    c.add_argument('--report',help='write JSON audit report')
    c.add_argument('--tokenizer',help='optional HF tokenizer to verify decoded answer spans exactly')
    f=subs.add_parser('finalize',help='Pool training threshold and export SCHEMA 1.0 labels for all splits')
    f.add_argument('--generations-dir',required=True)
    f.add_argument('--base-labels-dir',required=True)
    f.add_argument('--entropy-dir',required=True)
    f.add_argument('--output-dir',required=True)
    f.add_argument('--pilot',action='store_true',help='allow incomplete set, output threshold PILOT')
    f.add_argument('--full',action='store_true',help='require all full-size 8 split files; checks EOS')
    f.add_argument('--overwrite',action='store_true')
    a=p.parse_args()
    if a.command=='audit':
        result=audit_data(a.generated,a.samples,a.entropy,a.labels,a.split_ids,a.full,a.tokenizer)
        if a.report: save_json(a.report,result)
        print(json.dumps(result,indent=2,ensure_ascii=False))
        if result['errors']: sys.exit(2)
    else: finalize(a)

if __name__=='__main__': main()
