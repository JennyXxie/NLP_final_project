"""Stage-3 logic on CPU with a tiny randomly initialized Mistral (same architecture class,
no download). The real 7B run is checked by scripts/extract.py --check on Colab."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from transformers import MistralConfig, MistralForCausalLM  # noqa: E402

from halugen import extract as X  # noqa: E402
from halugen.io import read_jsonl  # noqa: E402

EOS, BOS, V = 2, 1, 300
LAYERS = [0, 2, 4]


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    cfg = MistralConfig(vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                        bos_token_id=BOS, eos_token_id=EOS, pad_token_id=EOS, attn_implementation="sdpa")
    return MistralForCausalLM(cfg).eval()


def _greedy(model, prompt, n_new, stop_eos=True):
    """Reference generation with KV cache, like Natalie's hf_backend.greedy (forced EOS optional)."""
    with torch.inference_mode():
        out = model.generate(torch.tensor([prompt]), attention_mask=torch.ones(1, len(prompt), dtype=torch.long),
                             max_new_tokens=n_new, do_sample=False, return_dict_in_generate=True,
                             output_logits=True, pad_token_id=EOS, eos_token_id=EOS)
    gen = out.sequences[0, len(prompt):]
    lp = torch.log_softmax(torch.stack(out.logits, 0)[:, 0].float(), -1).gather(1, gen[:, None])[:, 0]
    ids, lps = gen.tolist(), lp.tolist()
    if stop_eos and EOS not in ids:      # random model rarely emits EOS; append one to mimic the real files
        ids, lps = ids + [EOS], lps + [-0.1]
    return ids, lps


@pytest.fixture(scope="module")
def records(tiny):
    rng = np.random.default_rng(0)
    gens, labels = [], {}
    for k in range(13):
        P = int(rng.integers(5, 30))
        prompt = [BOS] + rng.integers(3, V, P - 1).tolist()
        ids, lps = _greedy(tiny, prompt, int(rng.integers(1, 12)), stop_eos=k % 4 != 0)  # some "truncated"
        G = len(ids) - (ids[-1] == EOS)
        rid = f"toy-{k}"
        gens.append({"id": rid, "prompt_token_ids": prompt, "greedy_token_ids": ids, "greedy_token_logprobs": lps})
        span = None if k % 5 == 0 else sorted(rng.choice(np.arange(G + 1), 2, replace=False).tolist())
        if span and span[0] == span[1]:
            span = None
        labels[rid] = {"id": rid, "answer_span": span}
    return gens, labels


def test_make_item_strips_eos_and_indexes():
    g = {"id": "a", "prompt_token_ids": [1, 5, 6], "greedy_token_ids": [7, 8, 9, EOS],
         "greedy_token_logprobs": [-.1, -.2, -.3, -.4]}
    it = X.make_item(g, {"answer_span": [1, 3]}, EOS)
    assert it.seq == [1, 5, 6, 7, 8, 9] and (it.P, it.G) == (3, 3)
    assert it.pos == {"end_of_question": 2, "final_token": 5, "last_answer_token": 3 + 3 - 1}
    assert it.saved_lps == [-.1, -.2, -.3]
    with pytest.raises(ValueError):                      # span may not cover the EOS
        X.make_item(g, {"answer_span": [2, 4]}, EOS)
    empty = X.make_item({**g, "greedy_token_ids": [EOS], "greedy_token_logprobs": [-.1]}, None, EOS)
    assert empty.pos["final_token"] is None and empty.failure == "empty_response"


def test_batched_matches_single_and_logprobs(tiny, records):
    gens, labels = records
    items = [X.make_item(g, labels[g["id"]], EOS) for g in gens]
    res, diffs = X.forward_batch(tiny, items, LAYERS, EOS)          # right padding, mixed lengths
    assert np.nanmax(diffs) < 1e-4, "teacher forcing must reproduce the cached-generation logprobs"
    for i, it in enumerate(items):
        one, _ = X.forward_single(tiny, it, LAYERS, EOS)
        for p in X.POSITIONS:
            np.testing.assert_allclose(one[p][0].astype(np.float32), res[p][i].astype(np.float32), atol=2e-3)


def test_positions_pick_the_right_token(tiny, records):
    """The extracted vector equals hidden_states[l][P + offset] from a plain unpadded call."""
    gens, labels = records
    g = next(g for g in gens if labels[g["id"]]["answer_span"])
    it = X.make_item(g, labels[g["id"]], EOS)
    with torch.inference_mode():
        hs = tiny(torch.tensor([it.seq]), output_hidden_states=True).hidden_states
    res, _ = X.forward_single(tiny, it, LAYERS, EOS)
    e = labels[g["id"]]["answer_span"][1]
    for li, l in enumerate(LAYERS):
        np.testing.assert_allclose(res["last_answer_token"][0, li], hs[l][0, it.P + e - 1].numpy(), atol=2e-3)
        np.testing.assert_allclose(res["final_token"][0, li], hs[l][0, len(it.seq) - 1].numpy(), atol=2e-3)
        np.testing.assert_allclose(res["end_of_question"][0, li], hs[l][0, it.P - 1].numpy(), atol=2e-3)


def test_dropping_eos_does_not_change_earlier_states(tiny, records):
    g = next(g for g in records[0] if g["greedy_token_ids"][-1] == EOS)
    full = g["prompt_token_ids"] + g["greedy_token_ids"]
    with torch.inference_mode():
        a = tiny(torch.tensor([full]), output_hidden_states=True).hidden_states[-1][0, :-1]
        b = tiny(torch.tensor([full[:-1]]), output_hidden_states=True).hidden_states[-1][0]
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_extract_split_resume_and_checks(tiny, records, tmp_path):
    gens, labels = records
    out = tmp_path / "toy_train.npz"
    s = X.extract_split(tiny, gens, labels, out, LAYERS, EOS, batch_size=4, shard_size=5, log=lambda *_: None)
    z = np.load(out)
    assert list(z["ids"]) == [g["id"] for g in gens]                 # original order restored
    assert z["final_token"].shape == (len(gens), len(LAYERS), 64) and z["final_token"].dtype == np.float16
    null = np.array([labels[g["id"]]["answer_span"] is None for g in gens])
    assert (~z["valid_last_answer_token"] == null).all()
    assert s["n_valid"]["last_answer_token"] == (~null).sum()
    # resume: same run skips every shard
    logs = []
    X.extract_split(tiny, gens, labels, out, LAYERS, EOS, batch_size=4, shard_size=5, log=logs.append)
    assert sum("skipping" in m for m in logs) == 3
    # changed spans (labels updated) must not silently reuse stale shards
    with pytest.raises(RuntimeError, match="overwrite"):
        X.extract_split(tiny, gens, None, out, LAYERS, EOS, batch_size=4, shard_size=5, log=lambda *_: None)
    rep = X.check_extraction(tiny, gens, labels, out, LAYERS, EOS, n=5)
    assert rep["ok"], rep
    assert json.loads(out.with_suffix(".summary.json").read_text())["n"] == len(gens)


# ---------------------------------------------------------------- contract with real pilot files
def test_pilot_labels_fit_generations(cfg):
    """Seongjun's spans index Natalie's greedy_token_ids and never cover the trailing </s>."""
    gpath = cfg["paths"]["generations_dir"] / "triviaqa_train.jsonl"
    lpath = cfg["paths"]["labels_dir"] / "triviaqa_train.jsonl"
    if not (gpath.exists() and lpath.exists()):
        pytest.skip("pilot files not present")
    gens, labels = read_jsonl(gpath), {r["id"]: r for r in read_jsonl(lpath)}
    assert {g["id"] for g in gens} <= set(labels)
    for g in gens:
        X.make_item(g, labels[g["id"]], EOS)                         # raises on any out-of-range span
