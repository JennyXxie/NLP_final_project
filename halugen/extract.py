"""Stage 3: hidden states at 3 token positions x 17 layers (Jenny).

One teacher-forced forward pass over `prompt_token_ids + greedy_token_ids` per record,
right-padded batches, no re-tokenization. Output per (dataset, split):

    outputs/hidden_states/{dataset}_{split}.npz
        ids                    [N] str     record ids, in generation-file order
        layers                 [L] int     hidden_states indices kept (0 = embeddings,
                                           l = output of block l, last one includes the final norm)
        end_of_question        [N, L, D] float16   state at the last prompt token
        final_token            [N, L, D] float16   state at the last response token (EOS excluded)
        last_answer_token      [N, L, D] float16   state at the last token of answer_span (zeros if null)
        valid_<position>       [N] bool    False where the row is all-zero (no span / empty response)
        lp_max_abs_diff        [N] float32 teacher-forced vs. saved greedy logprobs (offset check)

Token-index conventions (shared with SCHEMA.md):
  * P = len(prompt_token_ids). Response token i sits at absolute position P + i.
  * The generation file keeps the trailing </s> in greedy_token_ids. We drop it before
    the forward pass. Attention is causal, so no earlier hidden state changes, and
    `final_token` is the last *content* token (the state that predicts </s>).
  * answer_span = [s, e) indexes greedy_token_ids. last_answer_token = P + e - 1.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

POSITIONS = ("end_of_question", "final_token", "last_answer_token")


# --------------------------------------------------------------------------- pure index logic
def response_ids(rec: dict, eos_id: int) -> list[int]:
    """greedy_token_ids without the trailing </s> (if the model emitted one)."""
    ids = rec["greedy_token_ids"]
    return ids[:-1] if ids and ids[-1] == eos_id else list(ids)


@dataclass
class Item:
    id: str
    seq: list[int]                 # prompt + response (EOS stripped)
    P: int
    G: int
    pos: dict                      # position name -> absolute index, or None
    saved_lps: list[float]         # saved greedy logprobs for the G content tokens
    failure: str | None
    span: tuple | None = None


def make_item(gen: dict, label: dict | None, eos_id: int) -> Item:
    p, r = gen["prompt_token_ids"], response_ids(gen, eos_id)
    P, G = len(p), len(r)
    pos = {"end_of_question": P - 1, "final_token": P + G - 1 if G else None, "last_answer_token": None}
    failure = None if G else "empty_response"
    span = (label or {}).get("answer_span")
    if span is not None:
        s, e = span
        if not (0 <= s < e <= G):
            raise ValueError(f"{gen['id']}: answer_span {span} outside response of {G} content tokens")
        pos["last_answer_token"] = P + e - 1
    return Item(gen["id"], p + r, P, G, pos, gen["greedy_token_logprobs"][:G], failure,
                None if span is None else tuple(span))


# --------------------------------------------------------------------------- forward pass
def forward_batch(model, items: list[Item], layers: list[int], pad_id: int):
    """Right-padded forward pass. Returns ({position: [B, L, D] float16 np}, lp_max_abs_diff [B])."""
    import torch

    T = max(len(it.seq) for it in items)
    x = torch.full((len(items), T), pad_id, dtype=torch.long)
    m = torch.zeros_like(x)
    for i, it in enumerate(items):
        x[i, :len(it.seq)] = torch.tensor(it.seq)
        m[i, :len(it.seq)] = 1
    dev = model.device
    with torch.inference_mode():
        out = model(input_ids=x.to(dev), attention_mask=m.to(dev), output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
        assert len(hs) > max(layers), f"model has {len(hs)} hidden_states, asked for layer {max(layers)}"
        H = torch.stack([hs[l].to(dev) for l in layers], 1)          # [B, L, T, D]; .to: layers may sit on 2 GPUs
        res = {k: np.zeros((len(items), len(layers), H.shape[-1]), np.float16) for k in POSITIONS}
        diffs = np.full(len(items), np.nan, np.float32)
        for i, it in enumerate(items):
            for k in POSITIONS:
                a = it.pos[k]
                if a is not None:
                    res[k][i] = H[i, :, a].to(torch.float16).cpu().numpy()
            if it.G:
                lg = out.logits[i, it.P - 1: it.P + it.G - 1].float()  # logits at P+j-1 predict token j
                lp = torch.log_softmax(lg, -1).gather(1, torch.tensor(it.seq[it.P:], device=lg.device)[:, None])[:, 0]
                diffs[i] = float((lp.cpu() - torch.tensor(it.saved_lps)).abs().max())
        del out, hs, H
    return res, diffs


def forward_single(model, it: Item, layers: list[int], pad_id: int):
    return forward_batch(model, [it], layers, pad_id)


# --------------------------------------------------------------------------- driver
def shard_path(out_dir: Path, name: str, k: int) -> Path:
    return out_dir / "_shards" / name / f"shard_{k:04d}.npz"


def extract_split(model, gens: list[dict], labels: dict[str, dict] | None, out_path: Path, layers: list[int],
                  eos_id: int, batch_size: int = 8, shard_size: int = 256, log=print) -> dict:
    """Extract one (dataset, split). Resumable: finished shards are kept and skipped.

    Records are sorted by length before batching (less padding) but the merged file is
    written back in generation-file order.
    """
    out_path = Path(out_path)
    name = out_path.stem
    items = [make_item(g, (labels or {}).get(g["id"]), eos_id) for g in gens]
    shard_of = [items[i:i + shard_size] for i in range(0, len(items), shard_size)]
    t0 = time.time()
    for k, shard in enumerate(shard_of):
        sp = shard_path(out_path.parent, name, k)
        if sp.exists():
            z = np.load(sp, allow_pickle=False)
            if (list(z["ids"]) == [it.id for it in shard] and list(z["layers"]) == list(layers)
                    and np.array_equal(z["answer_span"], _spans(shard))):
                log(f"[extract] {name} shard {k}: exists, skipping")
                continue
            raise RuntimeError(f"{sp} was made with different ids/layers/answer_spans than this run "
                               "(e.g. labels arrived after a first pass). Re-run with --overwrite.")
        order = sorted(range(len(shard)), key=lambda i: len(shard[i].seq))
        acc = {p: [None] * len(shard) for p in POSITIONS}
        diffs = np.zeros(len(shard), np.float32)
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            res, d = forward_batch(model, [shard[i] for i in idx], layers, eos_id)
            for j, i in enumerate(idx):
                for p in POSITIONS:
                    acc[p][i] = res[p][j]
                diffs[i] = d[j]
        _atomic_savez(sp, ids=np.array([it.id for it in shard]), layers=np.array(layers), answer_span=_spans(shard),
                      lp_max_abs_diff=diffs, **{p: np.stack(acc[p]) for p in POSITIONS},
                      **{f"valid_{p}": np.array([it.pos[p] is not None for it in shard]) for p in POSITIONS})
        log(f"[extract] {name} shard {k + 1}/{len(shard_of)} done ({time.time() - t0:.0f}s)")
    return merge_shards(out_path, len(shard_of), items)


def _spans(items: list[Item]) -> np.ndarray:
    """[N, 2] response-relative answer spans, -1 where null (stored so a resume can't mix label versions)."""
    return np.array([[-1, -1] if it.span is None else list(it.span) for it in items], dtype=np.int32).reshape(-1, 2)


def merge_shards(out_path: Path, n_shards: int, items: list[Item]) -> dict:
    zs = [np.load(shard_path(out_path.parent, out_path.stem, k), allow_pickle=False) for k in range(n_shards)]
    keys = ["ids", "answer_span", "lp_max_abs_diff"] + list(POSITIONS) + [f"valid_{p}" for p in POSITIONS]
    merged = {k: np.concatenate([z[k] for z in zs]) for k in keys}
    merged["layers"] = zs[0]["layers"]
    assert list(merged["ids"]) == [it.id for it in items]
    _atomic_savez(out_path, **merged)
    failures = {it.id: it.failure for it in items if it.failure}
    summary = {
        "file": str(out_path), "n": len(items), "layers": merged["layers"].tolist(),
        "dim": int(merged["final_token"].shape[-1]),
        "n_valid": {p: int(merged[f"valid_{p}"].sum()) for p in POSITIONS},
        "lp_max_abs_diff": {"max": float(np.nanmax(merged["lp_max_abs_diff"])),
                            "mean": float(np.nanmean(merged["lp_max_abs_diff"]))},
        "failures": failures,
    }
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def _atomic_savez(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


# --------------------------------------------------------------------------- gate checks
def check_extraction(model, gens: list[dict], labels: dict | None, npz_path: Path, layers: list[int], eos_id: int,
                     n: int = 5, seed: int = 0, tol: float = 1e-2, lp_tol: float = 0.15) -> dict:
    """Stage-3 gate: (1) re-extract n random records unbatched, match batched result;
    (2) teacher-forced logprobs match saved greedy logprobs (offset check);
    (3) last_answer_token rows are all-zero exactly where answer_span is null."""
    z = np.load(npz_path, allow_pickle=False)
    ids = list(z["ids"])
    by_id = {g["id"]: g for g in gens}
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(ids), size=min(n, len(ids)), replace=False)
    report = {"rerun_max_abs_diff": {}, "lp_max_abs_diff": float(np.nanmax(z["lp_max_abs_diff"]))}
    for i in pick:
        it = make_item(by_id[ids[i]], (labels or {}).get(ids[i]), eos_id)
        res, _ = forward_single(model, it, layers, eos_id)
        d = max(float(np.abs(res[p][0].astype(np.float32) - z[p][i].astype(np.float32)).max()) for p in POSITIONS)
        # fp16 relative tolerance: hidden-state norms grow with depth, so compare scaled
        scale = max(1.0, float(np.abs(z["final_token"][i].astype(np.float32)).max()))
        report["rerun_max_abs_diff"][ids[i]] = {"abs": d, "rel": d / scale}
    report["rerun_ok"] = all(v["rel"] < tol for v in report["rerun_max_abs_diff"].values())
    report["lp_ok"] = report["lp_max_abs_diff"] < lp_tol
    zero_rows = ~np.any(z["last_answer_token"].reshape(len(ids), -1) != 0, axis=1)
    span_null = np.array([((labels or {}).get(x) or {}).get("answer_span") is None for x in ids])
    report["zero_rows_match_null_spans"] = bool((zero_rows == span_null).all())
    report["n_null_span"] = int(span_null.sum())
    report["ok"] = report["rerun_ok"] and report["lp_ok"] and report["zero_rows_match_null_spans"]
    return report
