"""Bug checks 1-4 + training evidence for one probe cell. CPU only (the tokenizer is only
used to decode positions). Reads train (+ val if present); never reads a test split.

    python scripts/probe_diagnostics.py --dataset triviaqa             # pilot: 5-fold CV on train
    python scripts/probe_diagnostics.py --dataset triviaqa --position last_answer_token

Writes outputs/diagnostics/{dataset}_{position}/: report.json, layer_c_sweep.csv,
learning_curve.csv, a shuffled-label control, and three figures (c_sweep.png, layer_sweep.png, learning_curve.png).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from halugen import diagnostics as DG  # noqa: E402
from halugen import probes as PR  # noqa: E402
from halugen.config import load_config  # noqa: E402


def load_split(paths, ds, split, position):
    lab_f = PR.find_file(paths["labels_dir"], ds, split, ".jsonl")
    npz_f = PR.find_file(paths["hidden_dir"], ds, split, ".npz")
    gen_f = PR.find_file(paths["generations_dir"], ds, split, ".jsonl")
    if not (lab_f.exists() and npz_f.exists() and gen_f.exists()):
        return None
    gens = {g["id"]: g for g in map(json.loads, open(gen_f))}
    z = np.load(npz_f)
    row = {x: i for i, x in enumerate(z["ids"].tolist())}
    valid = z[f"valid_{position}"]
    recs = [r for r in PR.load_labels(lab_f)
            if PR.usable(r, position == "last_answer_token") and r["id"] in row and valid[row[r["id"]]]]
    H = z[position][[row[r["id"]] for r in recs]]
    return recs, H, [gens[r["id"]] for r in recs], z["layers"].tolist()


def decode_positions(gens, recs, k=5):
    """Bug check 2: decode the token each saved position points at; none may be </s>."""
    from transformers import AutoTokenizer
    from halugen.extract import make_item
    tok = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.2")
    eos = tok.eos_token_id
    on_eos, shown = 0, []
    for g, r in zip(gens, recs):
        it = make_item(g, r, eos)
        full = g["prompt_token_ids"] + g["greedy_token_ids"]
        toks = {p: None if i is None else tok.convert_ids_to_tokens(full[i]) for p, i in it.pos.items()}
        on_eos += sum(i is not None and full[i] == eos for i in it.pos.values())
        if len(shown) < k:
            shown.append({"response": g["greedy_response"][:60], **toks})
    n_eos = sum(bool(g["greedy_token_ids"]) and g["greedy_token_ids"][-1] == eos for g in gens)
    return {"responses_ending_in_eos": n_eos, "positions_on_eos": on_eos, "ok": on_eos == 0, "examples": shown}, eos


def plots(out, sweep, lc, layer, C):
    try:
        import matplotlib
    except ImportError:
        print("[diag] matplotlib missing; skipping figures")
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in sweep if r["layer"] == layer]
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.semilogx([r["C"] for r in rows], [r["train_auroc"] for r in rows], "o-", label="train")
    ax.semilogx([r["C"] for r in rows], [r["val_auroc"] for r in rows], "o-", label="held-out")
    ax.set(xlabel="C (inverse L2 strength)", ylabel="error AUROC", title=f"Layer {layer}")
    ax.legend(), fig.tight_layout(), fig.savefig(out / "c_sweep.png", dpi=200)
    layers = sorted({r["layer"] for r in sweep})
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.plot(layers, [max(r["val_auroc"] for r in sweep if r["layer"] == l) for l in layers], "o-")
    ax.set(xlabel="layer", ylabel="held-out error AUROC (best C)"), fig.tight_layout()
    fig.savefig(out / "layer_sweep.png", dpi=200)
    if lc:
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        n = [r["n_train"] for r in lc]
        m, s = np.array([r["val_auroc_mean"] for r in lc]), np.array([r["val_auroc_std"] for r in lc])
        ax.plot(n, [r["train_auroc_mean"] for r in lc], "o-", label="train")
        ax.plot(n, m, "o-", label="held-out")
        ax.fill_between(n, m - s, m + s, alpha=.2)
        ax.set(xlabel="training examples", ylabel="error AUROC", title=f"Layer {layer}, C={C:g}")
        ax.legend(), fig.tight_layout(), fig.savefig(out / "learning_curve.png", dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--dataset", default="triviaqa")
    ap.add_argument("--position", default="final_token")
    ap.add_argument("--backend", default="sklearn", choices=["sklearn", "torch"])
    ap.add_argument("--no-decode", action="store_true", help="skip bug check 2 (needs the tokenizer)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    paths = cfg["paths"]
    out = paths["probes_dir"].parent / "diagnostics" / f"{args.dataset}_{args.position}"
    out.mkdir(parents=True, exist_ok=True)

    tr = load_split(paths, args.dataset, "train", args.position)
    va = load_split(paths, args.dataset, "val", args.position)
    if tr is None:
        sys.exit(f"need labels, generations and hidden states for {args.dataset}_train")
    recs, H, gens, layers = tr
    n_val = 0
    if va is not None:                                     # full data: one fold = (train, val)
        recs, H, gens, n_val = recs + va[0], np.concatenate([H, va[1]]), gens + va[2], len(va[0])
    y = PR.error_targets(recs)
    splits = DG.folds(y, n_val=n_val)
    mode = "train/val" if n_val else f"{len(splits)}-fold CV on train (no val split yet)"
    rep = {"dataset": args.dataset, "position": args.position, "mode": mode, "n": len(y), "n_errors": int(y.sum())}
    print(f"[diag] {args.dataset}/{args.position}: n={len(y)}, errors={y.sum()}, {mode}")

    rep["check1_label_direction"] = DG.check_label_direction(recs, y)
    if args.no_decode:
        eos = 2
    else:
        rep["check2_positions"], eos = decode_positions(gens, recs)
    mid = len(layers) // 2
    rep["check3_scaling"] = DG.check_scaling(H, y, splits, mid, backend=args.backend) | {"layer": layers[mid]}
    sweep = DG.layer_c_sweep(H, y, splits, layers, backend=args.backend)
    layer, C = DG.best(sweep)
    li = layers.index(layer)
    rep["check4_selected"] = {"layer": layer, "C": C, "val_auroc": next(
        r["val_auroc"] for r in sweep if r["layer"] == layer and r["C"] == C)}
    sel_auroc = rep["check4_selected"]["val_auroc"]
    rep["check1_label_direction"]["auroc_below_0.5"] = bool(sel_auroc < 0.5)

    X = H[:, li].astype(np.float64)
    rep["c_sweep_at_selected_layer"] = [r for r in sweep if r["layer"] == layer]
    n_tr = len(splits[0][0])
    sizes = ([s for s in (100, 200, 400, 600, 800, 1000, 1200) if s <= n_tr]
             or sorted({max(8, n_tr // 4), max(8, n_tr // 2), n_tr}))
    lc = DG.learning_curve(X, y, splits, C, sizes, backend=args.backend)
    rep["learning_curve"] = lc
    rep["overfit_tiny"] = DG.overfit_tiny(X, y, backend=args.backend)
    rep["shuffled_control"] = DG.shuffled_control(X, y, splits, C, backend=args.backend)
    F = np.stack([DG.logit_features(g, eos) for g in gens])
    rep["probe_vs_logits"] = DG.baselines_and_stacking(X, y, F, splits, C, backend=args.backend)
    if not n_val:                                         # pilot: the honest probe number
        rep["probe_nested_cv"] = DG.nested_probe_auroc(H, y, splits, layers, backend=args.backend)

    import csv
    for name, rows in (("layer_c_sweep", sweep), ("learning_curve", lc)):
        if rows:
            with open(out / f"{name}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader(), w.writerows(rows)
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    plots(out, sweep, lc, layer, C)

    s = rep
    print("1 label direction :", s["check1_label_direction"])
    if "check2_positions" in s:
        print("2 token positions :", {k: v for k, v in s["check2_positions"].items() if k != "examples"})
        for e in s["check2_positions"]["examples"]:
            print("     ", e)
    print("3 scaling         :", {k: round(v, 3) for k, v in s["check3_scaling"].items()})
    print("4 layer x C       :", s["check4_selected"])
    print("  train vs held-out AUROC by C at layer", layer)
    for r in s["c_sweep_at_selected_layer"]:
        print(f"     C={r['C']:<8g} train {r['train_auroc']:.3f}   held-out {r['val_auroc']:.3f}")
    print("  learning curve  :")
    for r in lc:
        print(f"     n={r['n_train']:<5d} train {r['train_auroc_mean']:.3f}   held-out {r['val_auroc_mean']:.3f} ± {r['val_auroc_std']:.3f}")
    print("  overfit tiny set:", s["overfit_tiny"])
    sc = s["shuffled_control"]
    print(f"  shuffled-label control: held-out {sc['val_auroc_mean']:.3f} ± {sc['val_auroc_std']:.3f} (expect ~0.5)")
    print("  probe vs logits (held-out error AUROC):", {k: round(v, 3) for k, v in s["probe_vs_logits"].items()})
    if not n_val:
        print("  NOTE: rows above pick layer/C on the same folds they report (optimistic).")
        print("  probe, nested CV (layer/C chosen inside each training fold):", s["probe_nested_cv"])
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
