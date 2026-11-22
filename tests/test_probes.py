"""Stage-4 logic on synthetic hidden states with a planted error signal (CPU, seconds)."""
import json
import pickle

import numpy as np
import pytest

from halugen import probes as PR

L, D = 3, 24
LAYERS = [0, 2, 4]


def _write_fake(tmp, sizes={"train": 120, "val": 60, "test": 80}, sources=PR.TRAIN_SOURCES + ("popqa",)):
    """Layer 1 carries the signal: error = x[0] + noise > 0; SE correlates with error."""
    rng = np.random.default_rng(0)
    lab, hid = tmp / "labels", tmp / "hidden"
    lab.mkdir()
    hid.mkdir()
    for ds in sources:
        for split, n in sizes.items():
            if (ds == "popqa") != (split == "test"):
                continue
            ids = [f"{ds}-{split}-{i}" for i in range(n)]
            H = rng.normal(size=(n, L, D)).astype(np.float16)
            err = (H[:, 1, 0].astype(float) + 0.5 * rng.normal(size=n) > 0).astype(int)
            se = np.clip(err * 1.2 + rng.normal(0, .5, n), 0, None).round(1)
            recs = []
            for i, x in enumerate(ids):
                span = None if i % 10 == 0 else [0, 2]
                correct = None if i % 17 == 0 else int(1 - err[i])
                recs.append({"id": x, "correct": correct, "semantic_entropy": None if i % 23 == 0 else float(se[i]),
                             "answer_span": span})
            with open(lab / f"{ds}_{split}.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in recs)
            valid_span = np.array([r["answer_span"] is not None for r in recs])
            last = H.copy()
            last[~valid_span] = 0
            np.savez(hid / f"{ds}_{split}.npz", ids=np.array(ids), layers=np.array(LAYERS),
                     final_token=H, last_answer_token=last, end_of_question=H,
                     valid_final_token=np.ones(n, bool), valid_last_answer_token=valid_span,
                     valid_end_of_question=np.ones(n, bool))
    return lab, hid


def test_se_threshold():
    assert PR.fit_se_threshold(np.array([0, 0, 0, 2, 2.1])) == 0.0
    assert PR.fit_se_threshold(np.array([0.5, 0.5])) is None


def test_usable_same_records_for_both_labels():
    rs = [{"correct": 1, "semantic_entropy": None, "answer_span": [0, 1]},
          {"correct": None, "semantic_entropy": 0.3, "answer_span": [0, 1]},
          {"correct": 0, "semantic_entropy": 0.3, "answer_span": None},
          {"correct": 0, "semantic_entropy": 0.3, "answer_span": [0, 1]}]
    assert [PR.usable(r, False) for r in rs] == [False, False, True, True]
    assert [PR.usable(r, True) for r in rs] == [False, False, False, True]


def test_mixed_draw_is_fixed_and_balanced(tmp_path):
    lab, _ = _write_fake(tmp_path)
    labels = {(d, s): PR.load_labels(lab / f"{d}_{s}.jsonl") for d in PR.TRAIN_SOURCES for s in ("train", "val")}
    a = PR.condition_records(labels, "mixed", "train", 42, {"train": 40, "val": 20})
    b = PR.condition_records(labels, "mixed", "train", 42, {"train": 40, "val": 20})
    assert [r["id"] for _, r in a] == [r["id"] for _, r in b] and len(a) == 120
    assert {d for d, _ in a} == set(PR.TRAIN_SOURCES)
    with pytest.raises(ValueError):
        PR.condition_records(labels, "triviaqa", "test")


def test_grid_selects_signal_layer_freezes_and_scores(tmp_path):
    lab, hid = _write_fake(tmp_path)
    out = tmp_path / "probes"
    probes = PR.train_all(lab, hid, out, c_grid=(0.01, 1.0), log=lambda *_: None)
    # 4 train sets x 2 labels x 4 (position, subset) variants
    assert len(probes) == 32 and len(list(out.glob("probe_*.pkl"))) == 32
    main = [p for p in probes if p.subset == "matched" and p.position != "end_of_question"]
    assert len(main) == 16
    assert all(p.layer == 2 for p in probes), [(p.cell, p.layer) for p in probes]
    assert all(p.val_auroc_error > 0.75 for p in probes)
    assert all((p.se_threshold is None) == (p.label == "correct") for p in probes)
    # matched subset: final_token and last_answer_token cells train on identical records
    by = {p.cell: p for p in probes}
    assert by["se|nq_open|final_token|matched"].train_ids == by["correct|nq_open|last_answer_token|matched"].train_ids
    rows = list(open(out / "selection_log.csv"))
    assert len(rows) == 1 + 32 * len(LAYERS) * 2

    with pytest.raises(RuntimeError, match="not frozen"):
        PR.score_frozen(out, lab, hid, [("popqa", "test")])
    PR.freeze(out)
    with pytest.raises(RuntimeError, match="frozen"):
        PR.train_all(lab, hid, out, log=lambda *_: None)
    rows = PR.score_frozen(out, lab, hid, [("popqa", "test")])
    methods = {r["method"] for r in rows}
    assert len(methods) == 32
    auc = PR.safe_auc([r["error"] for r in rows if r["method"] == "probe|correct|mixed|final_token|all"],
                      [r["score"] for r in rows if r["method"] == "probe|correct|mixed|final_token|all"])
    assert auc > 0.75
    # tampering after the freeze is caught
    p = out / "probe_correct_mixed_final_token_all.pkl"
    obj = pickle.loads(p.read_bytes())
    obj.C = 123.0
    p.write_bytes(pickle.dumps(obj))
    with pytest.raises(RuntimeError, match="changed"):
        PR.load_frozen(out)


def test_torch_loop_matches_sklearn():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 40))
    y = (X[:, 0] + X[:, 1] + rng.normal(size=300) > 0.8).astype(int)   # imbalanced -> class weights matter
    Xv = rng.normal(size=(200, 40))
    yv = (Xv[:, 0] + Xv[:, 1] + rng.normal(size=200) > 0.8).astype(int)
    for C in (1e-3, 1e-1):
        r = PR.parity_check(X, y, Xv, yv, C)
        assert r["ok"], r
        c1, b1 = PR._fit_lr(X, y, C, "sklearn")
        c2, b2 = PR._fit_lr(X, y, C, "torch")
        np.testing.assert_allclose(c1, c2, atol=2e-3)
