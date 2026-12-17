"""Stage 4: train the probe grid on train/val, then freeze it. CPU only.

    python scripts/train_probes.py                 # 16 main cells + variants -> outputs/probes/
    python scripts/train_probes.py --freeze        # gate 5: hash probes; test scoring unlocks
    python scripts/train_probes.py --score         # after freezing: write outputs/probe_scores.jsonl
    python scripts/train_probes.py --parity        # torch LBFGS loop vs sklearn on one cell

Test splits are never read before --freeze.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from halugen import probes as PR  # noqa: E402
from halugen.config import all_dataset_splits, load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--out", help="probe directory (default: paths.probes_dir)")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--parity", action="store_true")
    ap.add_argument("--trainsets", nargs="+", default=list(PR.TRAIN_SOURCES) + ["mixed"])
    ap.add_argument("--select-on", choices=["error", "se"])
    ap.add_argument("--se-threshold", choices=["sse", "median"])
    ap.add_argument("--no-variance", action="store_true", help="skip the 5 mixed redraws")
    args = ap.parse_args()

    cfg = load_config(args.config)
    pc, paths = cfg["probes"], cfg["paths"]
    out = Path(args.out) if args.out else paths["probes_dir"]

    if args.parity:
        return parity(cfg)
    if args.freeze:
        print(json.dumps(PR.freeze(out), indent=1))
        return
    if args.score:
        tests = [(d, s) for d, s in all_dataset_splits(cfg) if s == "test"]
        tests = [(d, s) for d, s in tests if (paths["hidden_dir"] / f"{d}_{s}.npz").exists()]
        rows = PR.score_frozen(out, paths["labels_dir"], paths["hidden_dir"], tests)
        dest = out.parent / "probe_scores.jsonl"
        with open(dest, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {len(rows)} rows for {tests} -> {dest}")
        return

    PR.train_all(paths["labels_dir"], paths["hidden_dir"], out, trainsets=args.trainsets,
                 backend=pc["backend"], select_on=args.select_on or pc["select_on"],
                 se_method=args.se_threshold or pc["se_threshold"], mix_seed=pc["mix_seed"],
                 extra_mix_seeds=() if args.no_variance else pc["extra_mix_seeds"], c_grid=pc["c_grid"])
    print(f"saved probes + selection_log.csv to {out}. Inspect, then run --freeze.")


def parity(cfg):
    """One cell (correct | triviaqa | final_token | matched), best layer by sklearn, compare AUROC."""
    paths = cfg["paths"]
    tr = [r for r in PR.load_labels(paths["labels_dir"] / "triviaqa_train.jsonl") if PR.usable(r, True)]
    va = [r for r in PR.load_labels(paths["labels_dir"] / "triviaqa_val.jsonl") if PR.usable(r, True)]
    st = PR.HiddenStore(paths["hidden_dir"])
    li = len(cfg["hidden_states"]["layers"]) // 2
    Xtr = st.get("triviaqa", "train", "final_token", [r["id"] for r in tr])[:, li].astype(np.float64)
    Xva = st.get("triviaqa", "val", "final_token", [r["id"] for r in va])[:, li].astype(np.float64)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    print(PR.parity_check((Xtr - mu) / sd, PR.error_targets(tr), (Xva - mu) / sd, PR.error_targets(va)))


if __name__ == "__main__":
    main()
