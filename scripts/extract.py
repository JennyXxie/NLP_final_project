"""Stage 3: hidden states for one or all (dataset, split). Resumable per shard.

    python scripts/extract.py --dataset triviaqa --split train            # pilot / one file
    python scripts/extract.py --dataset all --split all                   # full run
    python scripts/extract.py --dataset triviaqa --split train --check    # gate checks only

Reads  outputs/generations/{dataset}_{split}.jsonl   (Natalie, stage 1)
       outputs/labels/{dataset}_{split}.jsonl        (Seongjun, stage 2; optional, gives answer_span)
Writes outputs/hidden_states/{dataset}_{split}.npz (+ .summary.json, + .check.json with --check)

Without a labels file, last_answer_token rows are all zero (valid=False). When labels arrive,
re-run with --overwrite: the stored spans no longer match and resuming is refused on purpose.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from halugen import extract as X  # noqa: E402
from halugen.config import all_dataset_splits, load_config  # noqa: E402
from halugen.io import read_jsonl  # noqa: E402
from halugen.probes import find_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="all")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--overwrite", action="store_true", help="delete existing shards for these files first")
    ap.add_argument("--check", action="store_true", help="only run the stage-3 gate checks on existing files")
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--device", help="device_map for the model: default cuda; 'auto' splits it over all GPUs (Kaggle 2x T4)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    from halugen import hf_backend as hf
    from halugen.chat import load_tokenizer
    tok = load_tokenizer(cfg)
    model = hf.load_model(cfg, device=args.device)
    layers = cfg["hidden_states"]["layers"]
    out_dir = cfg["paths"]["hidden_dir"]

    pairs = [(d, s) for d, s in all_dataset_splits(cfg) if args.dataset in ("all", d) and args.split in ("all", s)]
    for ds, split in pairs:
        gpath = cfg["paths"]["generations_dir"] / f"{ds}_{split}.jsonl"
        gens = read_jsonl(gpath)[: args.limit] if args.limit else read_jsonl(gpath)
        if not gens:
            print(f"[extract] {ds}/{split}: no generations yet, skipping")
            continue
        lpath = find_file(cfg["paths"]["labels_dir"], ds, split, ".jsonl")   # nq_open or nq, etc.
        labels = {r["id"]: r for r in read_jsonl(lpath)} if lpath.exists() else None
        if labels is None:
            print(f"[extract] {ds}/{split}: no labels file -> last_answer_token will be all zero")
        else:
            missing = [g["id"] for g in gens if g["id"] not in labels]
            if missing:
                print(f"[warn] {len(missing)} generation ids have no label record (e.g. {missing[:3]})")
        out = out_dir / f"{ds}_{split}.npz"
        if not args.check:
            if args.overwrite:
                shutil.rmtree(X.shard_path(out_dir, out.stem, 0).parent, ignore_errors=True)
            task = cfg["datasets"][ds]["task"]
            bs = args.batch_size or cfg["hidden_states"]["batch_size"][task]
            summary = X.extract_split(model, gens, labels, out, layers, tok.eos_token_id, batch_size=bs,
                                      shard_size=cfg["hidden_states"]["shard_size"])
            print(json.dumps({k: v for k, v in summary.items() if k != "failures"}, indent=1),
                  f"\nfailures: {len(summary['failures'])}")
        rep = X.check_extraction(model, gens, labels, out, layers, tok.eos_token_id, seed=cfg["seed"])
        out.with_suffix(".check.json").write_text(json.dumps(rep, indent=1))
        print(f"[check] {ds}/{split}: {'PASS' if rep['ok'] else 'FAIL'}", json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
