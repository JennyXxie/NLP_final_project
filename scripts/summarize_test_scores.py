"""Test AUROC table from outputs/probe_scores.jsonl (written once by train_probes.py --score).

For every (test set, probe) it reports the probe's error AUROC and, on exactly the same
records, the training-free log-prob baselines -lp_mean and -lp_min (greedy answer, </s> dropped).
Writes outputs/probe_test_auroc.csv and prints the main table.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from halugen.config import load_config  # noqa: E402
from halugen.diagnostics import logit_features  # noqa: E402
from halugen.probes import safe_auc  # noqa: E402


def main():
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    paths = cfg["paths"]
    src = paths["probes_dir"].parent / "probe_scores.jsonl"
    rows = [json.loads(l) for l in open(src) if l.strip()]
    gens = {}
    for f in paths["generations_dir"].glob("*_test.jsonl"):
        for l in open(f):
            if l.strip():
                g = json.loads(l)
                gens[g["id"]] = logit_features(g, 2)
    by = defaultdict(list)
    for r in rows:
        by[(r["test_set"], r["method"])].append(r)
    out = []
    for (ts, m), rs in sorted(by.items()):
        y = np.array([r["error"] for r in rs])
        s = np.array([r["score"] for r in rs])
        F = np.stack([gens[r["id"]] for r in rs])
        out.append({"test_set": ts, "method": m, "n": len(rs), "error_rate": float(y.mean()),
                    "probe_auroc": safe_auc(y, s), "neg_lp_mean_auroc": safe_auc(y, -F[:, 0]),
                    "neg_lp_min_auroc": safe_auc(y, -F[:, 1])})
    dest = paths["probes_dir"].parent / "probe_test_auroc.csv"
    with open(dest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader(), w.writerows(out)
    print(f"{'test set':<15} {'probe (label|train|position|subset)':<48} {'n':>4} {'probe':>6} {'-lpmean':>8} {'-lpmin':>7}")
    for o in out:
        if o["method"].endswith("final_token|matched") or o["method"].endswith("last_answer_token|matched"):
            print(f"{o['test_set']:<15} {o['method'][6:]:<48} {o['n']:>4} {o['probe_auroc']:>6.3f} "
                  f"{o['neg_lp_mean_auroc']:>8.3f} {o['neg_lp_min_auroc']:>7.3f}")
    print(f"wrote {len(out)} rows -> {dest}")


if __name__ == "__main__":
    main()
