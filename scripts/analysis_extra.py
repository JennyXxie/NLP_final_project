"""Stage 5b: factor effects, subset AUROCs and examples from the frozen test scores. CPU only.

    python scripts/analysis_extra.py [--n-boot 2000] [--seed 0]

Reads only files already on main: outputs/probe_scores.jsonl (frozen scores), outputs/generations/*_test.jsonl,
outputs/labels/*_test.jsonl. No probe is refit. Writes:

  results/factor_effects.csv   paired bootstrap of the three design choices (H1-H3) and H4
      H1 label      AUROC(correctness-trained) - AUROC(SE-trained), same training set and position
      H2 diversity  AUROC(mixed) - AUROC(same-source) on in-domain tests,
                    AUROC(mixed) - mean AUROC(3 single-source probes) on PopQA/GSM8K
      H3 position   AUROC(last answer token) - AUROC(final token), same label and training set
      H4 GSM8K      AUROC(probe) - AUROC(-lp_mean); "no probe beats the baseline" holds if every CI upper
                    end is below +0.05
  results/subset_auroc.csv     AUROC of probes and baselines on subsets (answer length, model consistency)
                               and the share of errors each method flags when it flags as many answers
                               as there are errors
  results/analysis_examples.jsonl  test answers where the probe and -lp_mean disagree most
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from bootstrap_ci import auroc, boot_indices, ci  # noqa: E402
from halugen.config import load_config  # noqa: E402
from halugen.diagnostics import logit_features  # noqa: E402

IN_DOMAIN = ("triviaqa", "nq_open", "web_questions")
TRANSFER = ("popqa", "gsm8k")
TEST_ORDER = IN_DOMAIN + TRANSFER
SOURCES = IN_DOMAIN
POSITIONS = ("final_token", "last_answer_token")
EOS = 2


def m(label, train, pos):
    return f"probe|{label}|{train}|{pos}|matched"


def paired_groups(y, A, B, idx):
    """mean AUROC over score vectors A minus mean over B, on the same resamples."""
    def val(ix):
        yy = y[ix]
        return np.mean([auroc(yy, a[ix]) for a in A]) - np.mean([auroc(yy, b[ix]) for b in B])
    full = np.arange(len(y))
    d = np.array([val(ix) for ix in idx if 0 < y[ix].sum() < len(ix)])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    lo, hi = ci(d)
    return val(full), lo, hi, float(min(1.0, max(p, 1 / len(idx))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config(args.config)
    paths = cfg["paths"]
    root = paths["probes_dir"].parent.parent
    res = root / "results"
    res.mkdir(exist_ok=True)

    scores = {}
    for l in open(paths["probes_dir"].parent / "probe_scores.jsonl"):
        if l.strip():
            r = json.loads(l)
            scores.setdefault((r["test_set"], r["method"]), {})[r["id"]] = (r["score"], r["error"])
    gens, labs = {}, {}
    for ts in TEST_ORDER:
        for l in open(paths["generations_dir"] / f"{ts}_test.jsonl"):
            if l.strip():
                g = json.loads(l)
                gens[g["id"]] = g
        for l in open(paths["labels_dir"] / f"{ts}_test.jsonl"):
            if l.strip():
                r = json.loads(l)
                labs[r["id"]] = r

    rng = np.random.default_rng(args.seed)

    # ---- factor effects -------------------------------------------------------------------------
    def effect(ts, A, B):
        ids = sorted(set.intersection(*[set(scores[(ts, k)]) for k in A + B]))
        y = np.array([scores[(ts, A[0])][i][1] for i in ids])
        for k in A + B:  # every method must agree on the error label of every record
            assert all(scores[(ts, k)][i][1] == yy for i, yy in zip(ids, y)), (ts, k)
        SA = [np.array([scores[(ts, k)][i][0] for i in ids]) for k in A]
        SB = [np.array([scores[(ts, k)][i][0] for i in ids]) for k in B]
        idx = boot_indices(len(ids), args.n_boot, rng)
        return (len(ids),) + paired_groups(y, SA, SB, idx)

    rows = []

    def add(h, ts, label, train, pos, desc, A, B):
        n, d, lo, hi, p = effect(ts, A, B)
        rows.append({"hypothesis": h, "test_set": ts, "label": label, "train": train, "position": pos,
                     "comparison": desc, "n": n, "diff": d, "ci_lo": lo, "ci_hi": hi, "p": p})
        print(f"{h} {ts:<14} {label:<8} {train:<14} {pos:<18} {desc:<40} {d:+.3f} [{lo:+.3f}, {hi:+.3f}] p={p:.3f}",
              flush=True)

    for ts in TEST_ORDER:
        own = ts if ts in IN_DOMAIN else "single_avg"
        for pos in POSITIONS:
            # H1: label
            for train in (own, "mixed"):
                A = [m("correct", s, pos) for s in SOURCES] if train == "single_avg" else [m("correct", train, pos)]
                B = [m("se", s, pos) for s in SOURCES] if train == "single_avg" else [m("se", train, pos)]
                add("H1", ts, "", train, pos, "correctness - SE labels", A, B)
            # H2: diversity
            for label in ("correct", "se"):
                B = [m(label, s, pos) for s in SOURCES] if own == "single_avg" else [m(label, own, pos)]
                add("H2", ts, label, own, pos, f"mixed - {own}", [m(label, "mixed", pos)], B)
        # H3: position
        for label in ("correct", "se"):
            for train in (own, "mixed"):
                if train == "single_avg":
                    A = [m(label, s, "last_answer_token") for s in SOURCES]
                    B = [m(label, s, "final_token") for s in SOURCES]
                else:
                    A, B = [m(label, train, "last_answer_token")], [m(label, train, "final_token")]
                add("H3", ts, label, train, "", "last answer - final token", A, B)

    # H4: every correctness probe on GSM8K vs -lp_mean
    ts = "gsm8k"
    for train in SOURCES + ("mixed",):
        for pos in POSITIONS:
            k = m("correct", train, pos)
            ids = sorted(scores[(ts, k)])
            y = np.array([scores[(ts, k)][i][1] for i in ids])
            s = np.array([scores[(ts, k)][i][0] for i in ids])
            b = np.array([-logit_features(gens[i], EOS)[0] for i in ids])
            idx = boot_indices(len(ids), args.n_boot, rng)
            d, lo, hi, p = paired_groups(y, [s], [b], idx)
            rows.append({"hypothesis": "H4", "test_set": ts, "label": "correct", "train": train, "position": pos,
                         "comparison": "probe - (-lp_mean)", "n": len(ids), "diff": d, "ci_lo": lo, "ci_hi": hi,
                         "p": p})
            print(f"H4 {ts} {train:<14} {pos:<18} {d:+.3f} [{lo:+.3f}, {hi:+.3f}] p={p:.3f}", flush=True)

    with open(res / "factor_effects.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---- subsets --------------------------------------------------------------------------------
    # main probe per test set: correctness label, final token; same-source in-domain, mixed on transfer
    sub_rows = []
    for ts in TEST_ORDER:
        methods = {"probe_mixed_final": m("correct", "mixed", "final_token"),
                   "probe_mixed_last": m("correct", "mixed", "last_answer_token")}
        if ts in IN_DOMAIN:
            methods["probe_same_final"] = m("correct", ts, "final_token")
        ids = sorted(i for i in scores[(ts, methods["probe_mixed_final"])]
                     if labs[i].get("semantic_entropy") is not None)
        y = np.array([scores[(ts, methods["probe_mixed_final"])][i][1] for i in ids])
        S = {k: np.array([scores[(ts, v)][i][0] for i in ids]) for k, v in methods.items()}
        F = np.stack([logit_features(gens[i], EOS) for i in ids])
        S["neg_lp_mean"], S["neg_lp_min"] = -F[:, 0], -F[:, 1]
        S["semantic_entropy"] = np.array([labs[i]["semantic_entropy"] for i in ids], float)
        length = F[:, 4]
        consistent = np.array([labs[i]["se_label"] == "low" for i in ids])
        k_flag = int(y.sum())
        terc = np.quantile(length, [1 / 3, 2 / 3])
        subsets = {"all": np.ones(len(ids), bool),
                   "consistent (SE low)": consistent, "inconsistent (SE high)": ~consistent,
                   "short answer": length <= terc[0],
                   "medium answer": (length > terc[0]) & (length <= terc[1]),
                   "long answer": length > terc[1]}
        for name, msk in subsets.items():
            for meth, s in S.items():
                yy, ss = y[msk], s[msk]
                idx = boot_indices(int(msk.sum()), args.n_boot, rng)
                boots = [auroc(yy[ix], ss[ix]) for ix in idx]
                lo, hi = ci(boots)
                # flag the top-k answers of the whole test set (k = number of errors); share of this
                # subset's errors that get flagged
                flagged = np.zeros(len(ids), bool)
                flagged[np.argsort(-s, kind="mergesort")[:k_flag]] = True
                err = msk & (y == 1)
                sub_rows.append({"test_set": ts, "subset": name, "method": meth, "n": int(msk.sum()),
                                 "n_errors": int(yy.sum()), "auroc": auroc(yy, ss), "ci_lo": lo, "ci_hi": hi,
                                 "errors_flagged": float(flagged[err].mean()) if err.any() else float("nan"),
                                 "length_cut_tokens": "" if "answer" not in name else f"{terc[0]:.0f}/{terc[1]:.0f}"})
        print(f"subsets {ts}: n={len(ids)} errors={k_flag} consistent-error share="
              f"{(consistent & (y == 1)).sum() / max(k_flag, 1):.2f}", flush=True)
    with open(res / "subset_auroc.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sub_rows[0]))
        w.writeheader()
        w.writerows(sub_rows)

    # ---- examples -------------------------------------------------------------------------------
    def pct(v):
        return np.argsort(np.argsort(v, kind="mergesort"), kind="mergesort") / (len(v) - 1)

    ex = []
    for ts in ("triviaqa", "nq_open", "web_questions", "popqa"):
        key = m("correct", "mixed", "final_token")
        ids = sorted(scores[(ts, key)])
        y = np.array([scores[(ts, key)][i][1] for i in ids])
        pp = pct(np.array([scores[(ts, key)][i][0] for i in ids]))
        lp = pct(np.array([-logit_features(gens[i], EOS)[0] for i in ids]))
        for kind, gap in (("probe flags, log-prob misses", pp - lp), ("log-prob flags, probe misses", lp - pp)):
            order = [j for j in np.argsort(-gap, kind="mergesort") if y[j] == 1][:2]
            for j in order:
                g, lb = gens[ids[j]], labs[ids[j]]
                ex.append({"test_set": ts, "kind": kind, "id": ids[j], "question": g["question"],
                           "answer": g["greedy_response"][:200], "gold": g["gold_answers"][:3],
                           "probe_percentile": round(float(pp[j]), 3), "neg_lp_mean_percentile": round(float(lp[j]), 3),
                           "semantic_entropy": lb.get("semantic_entropy"), "se_label": lb.get("se_label")})
    with open(res / "analysis_examples.jsonl", "w") as f:
        for e in ex:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} effects, {len(sub_rows)} subset rows, {len(ex)} examples -> {res}")


if __name__ == "__main__":
    main()
