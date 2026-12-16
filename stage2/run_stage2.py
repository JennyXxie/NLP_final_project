#!/usr/bin/env python3
"""Stage-2 Mistral phases in ONE process, so vLLM loads the model once (Kaggle 2x T4).

    python stage2/run_stage2.py --phases smoke judge samples --tp 2

smoke    judge the 50 pilot TriviaQA questions again and compare correctness with
         triviaqa_train_pilot50_v2.jsonl (the validated pilot labels). Exits 1 below --min-agree.
judge    answer extraction + correctness (judge_prompt_runner_v3.process) for every factual
         generation file, train splits first.
samples  sampled-answer extraction (sample_semantic_v2_1.extract_all) for every factual file.

The logic is Seongjun's, unchanged: this only loops over files and shares one vLLM engine
(VllmBatchBackend / run_batched in judge_prompt_runner_v3.py). GSM8K uses the numeric path in
kaggle_stage2.sh. Outputs resume: rerunning skips finished questions and cached prompts.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


R = load("judge_prompt_runner_v3", HERE / "judge_prompt_runner_v3.py")
S = load("sample_semantic_v2_1", HERE / "sample_semantic_v2_1.py")


def read_jsonl(path: Path) -> list[dict]:
    # split on "\n" only: str.splitlines() would also split on U+2028 etc. inside JSON strings
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").split("\n") if x.strip()]


def factual_files(gen_dir: Path) -> list[Path]:
    files = [p for p in gen_dir.glob("*.jsonl") if not p.stem.startswith("gsm8k_")]
    return sorted(files, key=lambda p: (SPLIT_ORDER.get(p.stem.rsplit("_", 1)[1], 9), p.stem))


def judge_file(gen: Path, outdir: Path, llm, model: str = MODEL, limit: int | None = None) -> dict:
    b = R.VllmBatchBackend(model, outdir / f"{gen.stem}_vllm_cache.jsonl", llm=llm)

    def run(dry):
        if dry:
            with tempfile.TemporaryDirectory() as tmp:
                return R.process(gen, Path(tmp), b, model, "vllm", limit=limit)
        return R.process(gen, outdir, b, model, "vllm", limit=limit, resume=True)
    return R.run_batched(run, b)


def samples_file(gen: Path, out: Path, llm, model: str = MODEL) -> None:
    b = R.VllmBatchBackend(model, out.with_suffix(".vllm_cache.jsonl"), llm=llm)
    base = argparse.Namespace(generated=str(gen), runner=str(HERE / "judge_prompt_runner_v3.py"), model=model,
                              out=str(out), resume=True, limit=0, train_only=False, backend_obj=b)

    def run(dry):
        a = copy.copy(base)
        if dry:
            with tempfile.TemporaryDirectory() as tmp:
                a.out, a.resume = str(Path(tmp) / "dry.jsonl"), False
                return S.extract_all(a)
        return S.extract_all(a)
    out.parent.mkdir(parents=True, exist_ok=True)
    R.run_batched(run, b)


def smoke(gen_dir: Path, work: Path, pilot_labels: Path, llm, min_agree: float) -> bool:
    pilot = {r["id"]: r for r in read_jsonl(pilot_labels)}
    rows = [r for r in read_jsonl(gen_dir / "triviaqa_train.jsonl") if r["id"] in pilot]
    d = work / "smoke"
    d.mkdir(parents=True, exist_ok=True)
    gen = d / "triviaqa_train.jsonl"            # same stem as the real file, only the 50 pilot ids
    gen.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    res = judge_file(gen, d / "prompts", llm)
    new = {r["id"]: r for r in read_jsonl(res["correctness_path"])}
    ext = {r["id"]: r for r in read_jsonl(res["extraction_path"])}
    both = [i for i in pilot if i in new and pilot[i].get("correct") is not None and new[i].get("correct") is not None]
    agree = sum(pilot[i]["correct"] == new[i]["correct"] for i in both)
    print(f"[smoke] {len(rows)} pilot questions, {len(both)} comparable, correctness agreement "
          f"{agree}/{len(both)} = {agree / max(len(both), 1):.3f}")
    for i in both:
        if pilot[i]["correct"] != new[i]["correct"]:
            print(f"  differs {i}: pilot {pilot[i]['correct']} ({pilot[i].get('extracted_answer')!r}) "
                  f"-> now {new[i]['correct']} ({ext[i].get('extracted_answer')!r})")
    return bool(both) and agree / len(both) >= min_agree


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phases", nargs="+", choices=["smoke", "judge", "samples"], required=True)
    ap.add_argument("--generations-dir", default="outputs/generations")
    ap.add_argument("--work", default="outputs/work")
    ap.add_argument("--pilot-labels", default="triviaqa_train_pilot50_v2.jsonl")
    ap.add_argument("--min-agree", type=float, default=0.9)
    ap.add_argument("--tp", type=int, default=2, help="tensor parallel size (2 on Kaggle's 2x T4)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--only", nargs="+", help="restrict judge/samples to these file stems, e.g. triviaqa_test")
    args = ap.parse_args()
    gen_dir, work = Path(args.generations_dir), Path(args.work)

    files = factual_files(gen_dir)
    if args.only:
        files = [g for g in files if g.stem in set(args.only)]
        missing = set(args.only) - {g.stem for g in files}
        if missing:
            sys.exit(f"--only: no generation file for {sorted(missing)}")

    from vllm import LLM
    llm = LLM(model=args.model, dtype="float16", seed=0, tensor_parallel_size=args.tp,
              gpu_memory_utilization=0.90, max_model_len=4096, enforce_eager=True)

    if "smoke" in args.phases and not smoke(gen_dir, work, Path(args.pilot_labels), llm, args.min_agree):
        sys.exit("[smoke] agreement with the pilot labels is below --min-agree; stopping before the full run")
    if "judge" in args.phases:
        for g in files:
            print(f"[judge] {g.stem}", flush=True)
            judge_file(g, work / "prompts" / g.stem, llm, args.model)
    if "samples" in args.phases:
        for g in files:
            print(f"[samples] {g.stem}", flush=True)
            samples_file(g, work / "sample_answers" / f"{g.stem}.jsonl", llm, args.model)
    print("[run_stage2] done", flush=True)


if __name__ == "__main__":
    main()
