"""Report figures from result files already on main. Plotting only: no numbers are computed here
that are not in results/*.csv, outputs/diagnostics/ or outputs/probes/selection_log.csv.

    python scripts/make_figures.py            # writes report/figs/*.pdf (+ .png previews)
"""
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, OUT = ROOT / "results", ROOT / "report" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

# palette (validated categorical slots + blue ramp); text never wears a series colour
PROBE_SAME, PROBE_MIX, LP, SE, GRAY = "#1757ac", "#6aabf1", "#f47230", "#00b894", "#9c9c9c"
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
TEST = ["triviaqa", "nq_open", "web_questions", "popqa", "gsm8k"]
NAME = {"triviaqa": "TriviaQA", "nq_open": "NQ-open", "web_questions": "WebQuestions",
        "popqa": "PopQA", "gsm8k": "GSM8K", "mixed": "Mixed (all 3)"}
SHORT = {"triviaqa": "TriviaQA", "nq_open": "NQ", "web_questions": "WebQ", "popqa": "PopQA", "gsm8k": "GSM8K"}
GROUP = {"triviaqa": "in-domain", "nq_open": "in-domain", "web_questions": "in-domain",
         "popqa": "near transfer", "gsm8k": "far transfer"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 7.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False, "pdf.fonttype": 42,
})


def rows(path):
    return list(csv.DictReader(open(path)))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def bar_labels(ax, bars, vals, fmt="{:.2f}", pad=0.006, size=6.2, inside=False):
    for b, v in zip(bars, vals):
        if v != v:  # nan
            continue
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + pad, fmt.format(v), ha="center", va="bottom",
                fontsize=size, color=INK)


boot = {(r["test_set"], r["method"]): r for r in rows(RES / "bootstrap_ci.csv")}


def probe(label, train, pos):
    return f"probe|{label}|{train}|{pos}|matched"


# ---- Fig 1: main comparison ---------------------------------------------------------------------
def fig_main():
    fig, ax = plt.subplots(figsize=(5.5, 2.05))
    series = [("Probe, same dataset", PROBE_SAME), ("Probe, mixed training", PROBE_MIX),
              ("Log-prob (−lp_mean)", LP), ("Semantic entropy (10 samples)", SE)]
    w, gap = 0.2, 0.0
    for i, ts in enumerate(TEST):
        mix = boot[(ts, probe("correct", "mixed", "final_token"))]
        same = boot.get((ts, probe("correct", ts, "final_token")))
        vals = [float(same["probe_auroc"]) if same else float("nan"), float(mix["probe_auroc"]),
                float(mix["neg_lp_mean_auroc"]), float(mix["se_auroc"])]
        errs = [(float(same["probe_ci_lo"]), float(same["probe_ci_hi"])) if same else None,
                (float(mix["probe_ci_lo"]), float(mix["probe_ci_hi"])), None, None]
        present = [k for k in range(4) if vals[k] == vals[k]]
        offs = {k: (j - (len(present) - 1) / 2) * (w + gap) for j, k in enumerate(present)}
        for k in present:
            b = ax.bar(i + offs[k], vals[k] - 0.5, w, bottom=0.5, color=series[k][1], edgecolor="white",
                       linewidth=0.8, label=series[k][0] if i == 0 or (k == 0 and i == 0) else None)
            if errs[k]:
                ax.errorbar(i + offs[k], vals[k], yerr=[[vals[k] - errs[k][0]], [errs[k][1] - vals[k]]],
                            fmt="none", ecolor=INK2, elinewidth=0.6, capsize=1.5)
            ax.text(i + offs[k], 0.502, f"{vals[k]:.2f}", ha="center", va="bottom", fontsize=5.8,
                    color="white" if k == 0 else INK, rotation=90)
    ax.set_xticks(range(len(TEST)))
    ax.set_xticklabels([f"{NAME[t]}\n({GROUP[t]})" for t in TEST])
    ax.set_ylim(0.5, 0.9)
    ax.set_ylabel("Error-detection AUROC")
    ax.axvline(2.5, color=GRID, linewidth=0.8)
    grid(ax)
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h, lab, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.17), fontsize=6.8, handlelength=1.2)
    save(fig, "fig_main")


# ---- Fig 2: factor effects ----------------------------------------------------------------------
def fig_effects():
    fe = rows(RES / "factor_effects.csv")

    def pick(h, ts, **kw):
        for r in fe:
            if r["hypothesis"] == h and r["test_set"] == ts and all(r[k] == v for k, v in kw.items()):
                return r
        raise KeyError((h, ts, kw))

    panels = [
        ("Label: correctness − SE-trained", lambda ts: pick("H1", ts, train=ts if ts in GROUP and
                                                             GROUP[ts] == "in-domain" else "single_avg",
                                                             position="final_token")),
        ("Diversity: mixed − single-dataset", lambda ts: pick("H2", ts, label="correct", position="final_token")),
        ("Token: answer token − final token", lambda ts: pick("H3", ts, label="correct",
                                                             train=ts if GROUP[ts] == "in-domain" else "single_avg")),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.75), sharey=True)
    for ax, (title, get) in zip(axes, panels):
        for j, ts in enumerate(TEST):
            r = get(ts)
            d, lo, hi = float(r["diff"]), float(r["ci_lo"]), float(r["ci_hi"])
            sig = lo > 0 or hi < 0
            col = PROBE_SAME if d > 0 else LP
            ax.barh(j, d, 0.62, color=col if sig else "white", edgecolor=col, linewidth=0.9)
            ax.errorbar(d, j, xerr=[[d - lo], [hi - d]], fmt="none", ecolor=INK2, elinewidth=0.6, capsize=1.5)
            ax.text(hi + 0.012 if d >= 0 else lo - 0.012, j, f"{d:+.3f}", va="center",
                    ha="left" if d >= 0 else "right", fontsize=6.2)
        ax.axvline(0, color=INK2, linewidth=0.6)
        ax.set_title(title, fontsize=7.3, pad=3)
        ax.set_xlim(-0.2, 0.2)
        ax.set_xticks([-0.1, 0, 0.1])
        grid(ax, "x")
    axes[0].set_yticks(range(len(TEST)))
    axes[0].set_yticklabels([NAME[t] for t in TEST])
    axes[0].invert_yaxis()
    fig.supxlabel("Difference in AUROC (95% CI); filled = CI excludes 0", fontsize=6.8, y=-0.13)
    save(fig, "fig_effects")


# ---- Fig 3: transfer heatmap --------------------------------------------------------------------
def fig_transfer():
    trains = ["triviaqa", "nq_open", "web_questions", "mixed"]
    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
    fig, ax = plt.subplots(figsize=(3.2, 1.75))
    for i, tr in enumerate(trains):
        for j, ts in enumerate(TEST):
            r = boot[(ts, probe("correct", tr, "final_token"))]
            a, d = float(r["probe_auroc"]), float(r["diff_vs_neg_lp_mean"])
            ax.add_patch(plt.Rectangle((j, i), 0.96, 0.92, color=cmap((max(-0.15, min(0.15, d)) + 0.15) / 0.3)))
            same = tr == ts
            ax.text(j + 0.48, i + 0.36, f"{a:.2f}", ha="center", va="center", fontsize=7,
                    fontweight="bold" if same else "normal")
            ax.text(j + 0.48, i + 0.70, f"{d:+.2f}", ha="center", va="center", fontsize=5.6, color=INK2)
    ax.set_xlim(0, len(TEST))
    ax.set_ylim(len(trains), 0)
    ax.set_xticks([j + 0.48 for j in range(len(TEST))])
    ax.set_xticklabels([NAME[t] for t in TEST], fontsize=6.5)
    ax.set_yticks([i + 0.46 for i in range(len(trains))])
    ax.set_yticklabels([NAME[t] for t in trains], fontsize=6.5)
    ax.set_xlabel("Test set", fontsize=7)
    ax.set_ylabel("Probe trained on", fontsize=7)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-0.15, 0.15))
    cb = fig.colorbar(sm, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("AUROC − log-prob AUROC", fontsize=6.2)
    cb.ax.tick_params(labelsize=5.8, length=2)
    cb.outline.set_visible(False)
    save(fig, "fig_transfer")


# ---- Fig 4: consistent vs inconsistent errors ---------------------------------------------------
def fig_consistent():
    sub = rows(RES / "subset_auroc.csv")
    meth = [("probe_mixed_final", "Probe (mixed)", PROBE_MIX), ("neg_lp_mean", "Log-prob", LP),
            ("semantic_entropy", "Semantic entropy", SE)]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.85), sharey=True)
    for ax, (subset, title) in zip(axes, [("consistent (SE low)", "Errors the model repeats (low SE)"),
                                          ("inconsistent (SE high)", "Errors the model is unsure about (high SE)")]):
        for i, ts in enumerate(TEST):
            for k, (m, lab, col) in enumerate(meth):
                r = next(x for x in sub if x["test_set"] == ts and x["subset"] == subset and x["method"] == m)
                v = float(r["errors_flagged"])
                b = ax.bar(i + (k - 1) * 0.26, v, 0.26, color=col, edgecolor="white", linewidth=0.8,
                           label=lab if i == 0 else None)
                ax.text(i + (k - 1) * 0.26, v + 0.015, f"{v:.0%}".replace("%", ""), ha="center", va="bottom",
                        fontsize=5.6)
            n_err = next(x for x in sub if x["test_set"] == ts and x["subset"] == subset)["n_errors"]
            ax.text(i, -0.2, f"{n_err} err.", ha="center", fontsize=5.6, color=INK2)
        ax.set_xticks(range(len(TEST)))
        ax.set_xticklabels([SHORT[t] for t in TEST], fontsize=6.3)
        ax.set_title(title, fontsize=7.3, pad=3)
        ax.set_ylim(0, 1.08)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_yticklabels(["0", "25", "50", "75", "100"])
        grid(ax)
    axes[0].set_ylabel("% of errors flagged")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.07), fontsize=6.8)
    save(fig, "fig_consistent")


# ---- Fig 5: training evidence -------------------------------------------------------------------
def fig_training():
    cols = {"triviaqa": "#257de0", "nq_open": "#f47230", "web_questions": "#00b894"}
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.85))
    ax = axes[0]
    for ds, c in cols.items():
        lc = rows(ROOT / "outputs" / "diagnostics" / f"{ds}_final_token" / "learning_curve.csv")
        n = [int(r["n_train"]) for r in lc]
        ax.plot(n, [float(r["train_auroc_mean"]) for r in lc], color=c, linewidth=1.2, linestyle=(0, (3, 2)))
        ax.plot(n, [float(r["val_auroc_mean"]) for r in lc], color=c, linewidth=1.6, marker="o", markersize=3,
                label=NAME[ds])
        rep = json.load(open(ROOT / "outputs" / "diagnostics" / f"{ds}_final_token" / "report.json"))
        ax.plot([1120], [rep["shuffled_control"]["val_auroc_mean"]], marker="x", color=c, markersize=4)
    ax.text(1120, 0.47, "shuffled\nlabels", fontsize=5.6, color=INK2, ha="center", va="top")
    ax.text(420, 0.935, "dashed = train AUROC", fontsize=5.8, color=INK2)
    ax.set_xlabel("Training examples")
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.4, 1.0)
    ax.set_title("Learning curve, final token", fontsize=7.3, pad=3)
    grid(ax)
    ax.legend(fontsize=6.2, loc="lower right", bbox_to_anchor=(0.86, 0.1))
    ax.set_xlim(50, 1200)

    ax = axes[1]
    sel = rows(ROOT / "outputs" / "probes" / "selection_log.csv")
    chosen = {r["cell"]: int(r["layer"]) for r in json.load(open(ROOT / "outputs" / "probes" / "selected.json"))}
    for ds, c in cols.items():
        for pos, ls in (("final_token", "-"), ("last_answer_token", (0, (1, 1.2)))):
            cell = f"correct|{ds}|{pos}|matched"
            best = {}
            for r in sel:
                if r["cell"] == cell:
                    L = int(r["layer"])
                    best[L] = max(best.get(L, 0), float(r["val_auroc_error"]))
            Ls = sorted(best)
            ax.plot(Ls, [best[L] for L in Ls], color=c, linewidth=1.3, linestyle=ls)
            L = chosen[cell]
            ax.plot([L], [best[L]], marker="o", markersize=3.2, color=c, markeredgecolor="white",
                    markeredgewidth=0.6)
    ax.plot([], [], color=INK2, linewidth=1.3, label="final token")
    ax.plot([], [], color=INK2, linewidth=1.3, linestyle=(0, (1, 1.2)), label="answer token")
    ax.legend(fontsize=6.2, loc="lower right")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Validation AUROC")
    ax.set_xticks(range(0, 33, 4))
    ax.set_title("Layer sweep (dot = selected layer)", fontsize=7.3, pad=3)
    grid(ax)
    fig.tight_layout(w_pad=2)
    save(fig, "fig_training")


# ---- Fig 6: token cap + comparison with Orgad et al. --------------------------------------------
# Orgad et al. (ICLR 2025), Table 1, Mistral-7b-Instruct on TriviaQA (AUC, mean of 5 runs).
ORGAD_TRIVIAQA = {"Logit mean": 0.60, "Logit min": 0.63, "Probe, last\ngenerated token": 0.71,
                  "Probe, exact\nanswer token": 0.85}


def fig_cap_and_orgad():
    tex = (RES / "truncation_table.tex").read_text()

    def row(name):
        m = re.search(re.escape(name) + r"\s*&[^&]*&\s*([\d.]+)\s*&\s*([\d.]+)\s*&\s*([\d.]+)\s*&\s*([\d.]+)", tex)
        return [float(x) for x in m.groups()]

    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.8), gridspec_kw={"width_ratios": [1, 1.5]})
    ax = axes[0]
    groups = [("Factual\n(5,000 q.)", row("All factual")), ("GSM8K\n(500 q.)", row("GSM8K test"))]
    for i, (lab, (g_old, g_new, s_old, s_new)) in enumerate(groups):
        for k, (v, col, name) in enumerate([(g_old, GRAY, "48-token cap"), (g_new, PROBE_SAME, "new cap")]):
            b = ax.bar(i * 2.3 + k * 0.42, v, 0.4, color=col, label=name if i == 0 else None, edgecolor="white")
            ax.text(b[0].get_x() + 0.2, v + 0.3, f"{v:.1f}", ha="center", fontsize=5.8)
        for k, (v, col) in enumerate([(s_old, GRAY), (s_new, PROBE_SAME)]):
            b = ax.bar(i * 2.3 + 0.95 + k * 0.42, v, 0.4, color=col, edgecolor="white", hatch="////", linewidth=0)
            ax.text(b[0].get_x() + 0.2, v + 0.3, f"{v:.1f}", ha="center", fontsize=5.8)
    ax.set_xticks([0.21, 1.16, 2.51, 3.46])
    ax.set_xticklabels(["greedy", "samples", "greedy", "samples"], fontsize=6)
    for i, (lab, _) in enumerate(groups):
        ax.text(i * 2.3 + 0.68, -4.2, lab, ha="center", va="top", fontsize=6.4)
    ax.set_ylabel("% of outputs cut off")
    ax.set_ylim(0, 17)
    ax.set_title("Token cap: 48 → 256 (1,024 for GSM8K)", fontsize=7.3, pad=3)
    ax.legend(fontsize=6.2, loc="upper left")
    grid(ax)

    ax = axes[1]
    ours = boot[("triviaqa", probe("correct", "triviaqa", "final_token"))]
    ours_ans = boot[("triviaqa", probe("correct", "triviaqa", "last_answer_token"))]
    cats = list(ORGAD_TRIVIAQA)
    ourv = [float(ours["neg_lp_mean_auroc"]), float(ours["neg_lp_min_auroc"]), float(ours["probe_auroc"]),
            float(ours_ans["probe_auroc"])]
    for i, c in enumerate(cats):
        for k, (v, col, lab) in enumerate([(ORGAD_TRIVIAQA[c], GRAY, "Orgad et al. (long answers)"),
                                           (ourv[i], PROBE_SAME, "Ours (short answers)")]):
            b = ax.bar(i + (k - 0.5) * 0.38, v - 0.5, 0.36, bottom=0.5, color=col, edgecolor="white",
                       label=lab if i == 0 else None)
            ax.text(i + (k - 0.5) * 0.38, v + 0.006, f"{v:.2f}", ha="center", fontsize=5.8)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats, fontsize=6)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("AUROC")
    ax.set_title("TriviaQA, Mistral-7B-Instruct: ours vs. Orgad et al.", fontsize=7.3, pad=3)
    ax.legend(fontsize=6.2, loc="upper left", ncol=2)
    grid(ax)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_cap_orgad")


if __name__ == "__main__":
    fig_main()
    fig_effects()
    fig_transfer()
    fig_consistent()
    fig_training()
    fig_cap_and_orgad()
