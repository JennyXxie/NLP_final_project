"""Stage 5: bootstrap 95% CIs and paired significance tests for the frozen test scores. CPU only.

    python scripts/bootstrap_ci.py [--n-boot 2000] [--seed 0]

Inputs (all on main): outputs/probe_scores.jsonl (written once by train_probes.py --score after
--freeze), outputs/generations/*_test.jsonl (greedy log-probs) and outputs/labels/*_test.jsonl
(semantic entropy). Nothing here can change a probe.

For every (test set, probe) row:
  * probe AUROC for detecting errors, with a percentile bootstrap 95% CI (records resampled
    with replacement, resamples with one class skipped)
  * baselines on EXACTLY the same records: -lp_mean, -lp_min (greedy answer, </s> dropped) and
    semantic entropy (on the records that have it; its own n is reported)
  * paired bootstrap of AUROC(probe) - AUROC(baseline): same resampled records for both, 95% CI
    and a two-sided p-value (2 x the smaller tail of the difference distribution, floor 1/n_boot)

Writes results/bootstrap_ci.csv (every probe) and results/BOOTSTRAP.md (main correctness probes).
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from halugen.config import load_config  # noqa: E402
from halugen.diagnostics import logit_features  # noqa: E402

IN_DOMAIN = ("triviaqa", "nq_open", "web_questions")
TEST_ORDER = ("triviaqa", "nq_open", "web_questions", "popqa", "gsm8k")


def auroc(y, s):
    """Mann-Whitney AUROC with average ranks for ties; nan if one class only."""
    y = np.asarray(y)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = np.asarray(s)[order]
    ranks = np.empty(len(s), float)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot_indices(n, n_boot, rng):
    return rng.integers(0, n, size=(n_boot, n))


def ci(vals):
    v = np.asarray(vals)
    v = v[~np.isnan(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


def paired(y, a, b, idx):
    """AUROC(a) - AUROC(b) on the same resamples: point, CI, two-sided p."""
    d = []
    for ix in idx:
        ya = y[ix]
        if 0 < ya.sum() < len(ya):
            d.append(auroc(ya, a[ix]) - auroc(ya, b[ix]))
    d = np.array(d)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return auroc(y, a) - auroc(y, b), ci(d), float(max(p, 1 / len(idx)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config(args.config)
    paths = cfg["paths"]
    root = paths["probes_dir"].parent.parent
    scores = [json.loads(l) for l in open(paths["probes_dir"].parent / "probe_scores.jsonl") if l.strip()]

    lp, se = {}, {}
    for ts in TEST_ORDER:
        for l in open(paths["generations_dir"] / f"{ts}_test.jsonl"):
            if l.strip():
                g = json.loads(l)
                lp[g["id"]] = logit_features(g, 2)
        for l in open(paths["labels_dir"] / f"{ts}_test.jsonl"):
            if l.strip():
                r = json.loads(l)
                se[r["id"]] = r.get("semantic_entropy")

    groups = defaultdict(list)
    for r in scores:
        groups[(r["test_set"], r["method"])].append(r)

    rng = np.random.default_rng(args.seed)
    out = []
    for (ts, method), rs in sorted(groups.items(), key=lambda k: (TEST_ORDER.index(k[0][0]), k[0][1])):
        y = np.array([r["error"] for r in rs])
        s = np.array([r["score"] for r in rs])
        F = np.stack([lp[r["id"]] for r in rs])
        base = {"neg_lp_mean": -F[:, 0], "neg_lp_min": -F[:, 1]}
        idx = boot_indices(len(y), args.n_boot, rng)
        a = auroc(y, s)
        boots = [auroc(y[ix], s[ix]) for ix in idx]
        row = {"test_set": ts, "method": method, "n": len(y), "n_errors": int(y.sum()),
               "probe_auroc": a, "probe_ci_lo": ci(boots)[0], "probe_ci_hi": ci(boots)[1]}
        for name, b in base.items():
            d, (lo, hi), p = paired(y, s, b, idx)
            row |= {f"{name}_auroc": auroc(y, b), f"diff_vs_{name}": d,
                    f"diff_vs_{name}_ci_lo": lo, f"diff_vs_{name}_ci_hi": hi, f"p_vs_{name}": p}
        keep = np.array([se.get(r["id"]) is not None for r in rs])
        ys, ss, es = y[keep], s[keep], np.array([se[r["id"]] for r, k in zip(rs, keep) if k], float)
        idx_se = boot_indices(len(ys), args.n_boot, rng)
        d, (lo, hi), p = paired(ys, ss, es, idx_se)
        row |= {"se_n": int(keep.sum()), "probe_auroc_on_se_subset": auroc(ys, ss), "se_auroc": auroc(ys, es),
                "diff_vs_se": d, "diff_vs_se_ci_lo": lo, "diff_vs_se_ci_hi": hi, "p_vs_se": p}
        out.append(row)
        print(f"{ts:<14} {method:<55} AUROC {a:.3f} [{row['probe_ci_lo']:.3f}, {row['probe_ci_hi']:.3f}]"
              f"  vs -lp_mean {row['diff_vs_neg_lp_mean']:+.3f} (p={row['p_vs_neg_lp_mean']:.3f})", flush=True)

    res = root / "results"
    res.mkdir(exist_ok=True)
    with open(res / "bootstrap_ci.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    def fmt(r, k):
        return f"{r[k]:+.3f} [{r[k + '_ci_lo']:+.3f}, {r[k + '_ci_hi']:+.3f}], p={r['p_vs' + k[len('diff_vs'):]]:.3f}"

    main_methods = []
    for ts in TEST_ORDER:
        srcs = [ts, "mixed"] if ts in IN_DOMAIN else ["mixed"]
        for src in srcs:
            for pos in ("final_token", "last_answer_token"):
                main_methods.append((ts, f"probe|correct|{src}|{pos}|matched"))
    by = {(r["test_set"], r["method"]): r for r in out}
    lines = [
        "# Bootstrap 95% CIs and paired tests (frozen test scores)",
        "",
        f"Percentile bootstrap, {args.n_boot} resamples of test records (seed {args.seed}); differences are paired "
        "(same resampled records for probe and baseline); p is two-sided. Baselines need no training. "
        "Semantic entropy is compared on the records that have it (n in the last column). "
        "Every probe, label and position: `results/bootstrap_ci.csv`.",
        "",
        "| Test set | Probe (train set, position) | n (err) | Probe AUROC [95% CI] | −lp_mean | Δ vs −lp_mean | −lp_min | Δ vs −lp_min | SE | Δ vs SE (n) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key in main_methods:
        r = by.get(key)
        if r is None:
            continue
        _, _, src, pos, _ = r["method"].split("|")
        lines.append(
            f"| {r['test_set']} | {src}, {pos.replace('_token', '')} | {r['n']} ({r['n_errors']}) | "
            f"{r['probe_auroc']:.3f} [{r['probe_ci_lo']:.3f}, {r['probe_ci_hi']:.3f}] | "
            f"{r['neg_lp_mean_auroc']:.3f} | {fmt(r, 'diff_vs_neg_lp_mean')} | "
            f"{r['neg_lp_min_auroc']:.3f} | {fmt(r, 'diff_vs_neg_lp_min')} | "
            f"{r['se_auroc']:.3f} | {fmt(r, 'diff_vs_se')} ({r['se_n']}) |")
    (res / "BOOTSTRAP.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(out)} rows -> {res / 'bootstrap_ci.csv'} and {res / 'BOOTSTRAP.md'}")


if __name__ == "__main__":
    main()
