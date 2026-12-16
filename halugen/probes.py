"""Stage 4: linear probes on frozen hidden states (Jenny).

One L2-regularized logistic regression per cell
    (label, train set, position, subset)
    label     correct  -> target 1 - correct (1 = error)
              se       -> target semantic_entropy > t, t fit on THIS cell's train records
    train set triviaqa | nq_open | web_questions (1,200 each) | mixed (400 + 400 + 400, seed 42)
    position  final_token | last_answer_token | end_of_question (bonus row)
    subset    matched  -> only records with a non-null answer_span (same records for every position)
              all      -> every usable record (not defined for last_answer_token)

Layer and C are chosen per cell on that cell's *validation* split only. Selection metric
is val ERROR AUROC for both labels (an optional `select_on="se"` variant uses the
val SE-label AUROC, which needs no gold labels). Nothing in this module reads a test
split: `train_all` refuses any split other than train/val, and test scoring in
`score_frozen` refuses to run until every cell is frozen (FROZEN.json + hashes).
"""
from __future__ import annotations

import csv
import hashlib
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

TRAIN_SOURCES = ("triviaqa", "nq_open", "web_questions")
LABELS = ("correct", "se")
C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2)
DEFAULT_POSITIONS = (("final_token", "matched"), ("last_answer_token", "matched"),
                     ("final_token", "all"), ("end_of_question", "matched"))


# --------------------------------------------------------------------------- file names
# Natalie's repo names datasets nq_open / web_questions; the team SCHEMA v1.0 (and Seongjun's
# export_labels) uses nq / webq. Accept either spelling on disk.
ALIASES = {"nq_open": "nq", "web_questions": "webq", "nq": "nq_open", "webq": "web_questions"}


def find_file(d: Path, ds: str, split: str, ext: str) -> Path:
    d = Path(d)
    for name in (ds, ALIASES.get(ds)):
        if name and (d / f"{name}_{split}{ext}").exists():
            return d / f"{name}_{split}{ext}"
    return d / f"{ds}_{split}{ext}"


# --------------------------------------------------------------------------- labels
def usable(r: dict, require_span: bool) -> bool:
    """The ONE null-handling rule. Both labels must exist so correctness and SE cells
    see identical records; refusals (correct = null) are excluded everywhere."""
    if r.get("correct") is None or r.get("semantic_entropy") is None:
        return False
    return r.get("answer_span") is not None if require_span else True


def fit_se_threshold(se: np.ndarray, method: str = "sse") -> float | None:
    """Kossen et al.: split that minimizes within-group SSE. high = se > t."""
    se = np.asarray(se, float)
    if method == "median":
        return float(np.median(se))
    best_sse, best_t = np.inf, None
    for t in np.unique(se)[:-1]:
        lo, hi = se[se <= t], se[se > t]
        sse = ((lo - lo.mean()) ** 2).sum() + ((hi - hi.mean()) ** 2).sum()
        if sse < best_sse:
            best_sse, best_t = sse, float(t)
    return best_t


def targets(recs: list[dict], label: str, thr: float | None) -> np.ndarray:
    if label == "correct":
        return np.array([1 - int(r["correct"]) for r in recs])
    return np.array([int(r["semantic_entropy"] > thr) for r in recs])


def error_targets(recs):
    return np.array([1 - int(r["correct"]) for r in recs])


def safe_auc(y, s) -> float:
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


# --------------------------------------------------------------------------- logistic regression
class TorchLogReg:
    """Our own training loop: L2 logistic regression, full-batch LBFGS.

    Same objective as sklearn's LogisticRegression(C, class_weight="balanced"):
        C * sum_i w_i * logloss_i + 0.5 * ||coef||^2      (intercept unpenalized)
    scaled by 1/(C*n) for conditioning, which does not move the minimizer.
    """

    def __init__(self, C: float, max_iter: int = 500, tol: float = 1e-6):
        self.C, self.max_iter, self.tol = C, max_iter, tol

    def fit(self, X, y):
        import torch
        X = torch.as_tensor(X, dtype=torch.float64)
        y = torch.as_tensor(y, dtype=torch.float64)
        n = len(y)
        n_pos = y.sum()
        w_i = torch.where(y == 1, n / (2 * n_pos), n / (2 * (n - n_pos)))
        w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
        b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1, max_iter=self.max_iter, tolerance_grad=self.tol,
                                tolerance_change=1e-12, history_size=20, line_search_fn="strong_wolfe")
        bce = torch.nn.functional.binary_cross_entropy_with_logits

        def closure():
            opt.zero_grad()
            loss = (bce(X @ w + b, y, weight=w_i, reduction="sum") + 0.5 / self.C * (w @ w)) / n
            loss.backward()
            return loss

        opt.step(closure)
        self.coef_ = w.detach().numpy()
        self.intercept_ = float(b.detach())
        return self

    def decision_function(self, X):
        return np.asarray(X, np.float64) @ self.coef_ + self.intercept_


def _fit_lr(X, y, C, backend):
    if backend == "torch":
        m = TorchLogReg(C).fit(X, y)
        return m.coef_.astype(np.float64), m.intercept_
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(X, y)
    return m.coef_[0].astype(np.float64), float(m.intercept_[0])


@dataclass
class Probe:
    """Everything needed to score new data; plain arrays so it outlives library versions."""
    cell: str
    label: str
    trainset: str
    position: str
    subset: str
    layer: int                 # hidden_states index (not list position)
    layer_idx: int             # index into the npz layer axis
    C: float
    se_threshold: float | None
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    val_auroc_error: float
    val_auroc_se: float
    n_train: int
    n_val: int
    train_pos_rate: float
    train_ids: list = field(repr=False, default_factory=list)
    backend: str = "torch"
    select_on: str = "error"

    def score(self, H_pos: np.ndarray) -> np.ndarray:
        """H_pos: [N, L, D] array for this probe's position. Higher = more likely an error."""
        X = (H_pos[:, self.layer_idx].astype(np.float64) - self.mean) / self.scale
        return 1 / (1 + np.exp(-(X @ self.coef + self.intercept)))


# --------------------------------------------------------------------------- data
class HiddenStore:
    """Lazy access to outputs/hidden/{dataset}_{split}.npz; loads one position array at a time."""

    def __init__(self, hidden_dir: Path):
        self.dir, self._z, self._cache = Path(hidden_dir), {}, {}

    def _npz(self, ds, split):
        k = (ds, split)
        if k not in self._z:
            self._z[k] = np.load(find_file(self.dir, ds, split, ".npz"), allow_pickle=False)
        return self._z[k]

    def layers(self, ds, split) -> list[int]:
        return self._npz(ds, split)["layers"].tolist()

    def get(self, ds, split, position, ids: list[str]) -> np.ndarray:
        k = (ds, split, position)
        if k not in self._cache:
            z = self._npz(ds, split)
            self._cache[k] = ({x: i for i, x in enumerate(z["ids"].tolist())}, z[position])
        index, arr = self._cache[k]
        return arr[[index[x] for x in ids]]


def load_labels(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def condition_records(labels: dict[tuple[str, str], list[dict]], trainset: str, split: str,
                      mix_seed: int = 42, n_mix: dict | None = None) -> list[tuple[str, dict]]:
    """Return [(dataset, record)] for a train condition. Mixed draws a fixed id list per
    source (before null filtering, so every cell of the condition starts from the same draw)."""
    if split not in ("train", "val"):
        raise ValueError(f"probe training never reads split {split!r}")
    if trainset != "mixed" and not trainset.startswith("mixed_s"):
        return [(trainset, r) for r in labels[(trainset, split)]]
    n_mix = n_mix or {"train": 400, "val": 100}
    rng = np.random.default_rng(mix_seed)
    out = []
    for ds in TRAIN_SOURCES:
        recs = labels[(ds, split)]
        k = min(n_mix[split], len(recs))
        out += [(ds, recs[i]) for i in sorted(rng.choice(len(recs), k, replace=False))]
    return out


def stack(store: HiddenStore, split: str, position: str, pairs: list[tuple[str, dict]]) -> np.ndarray:
    """[N, L, D] float16 in the order of `pairs`, pulling from each source's npz."""
    out = None
    by_ds: dict[str, list[int]] = {}
    for i, (ds, _) in enumerate(pairs):
        by_ds.setdefault(ds, []).append(i)
    for ds, idx in by_ds.items():
        A = store.get(ds, split, position, [pairs[i][1]["id"] for i in idx])
        if out is None:
            out = np.empty((len(pairs),) + A.shape[1:], A.dtype)
        out[idx] = A
    return out


# --------------------------------------------------------------------------- one cell
def fit_cell(label, trainset, position, subset, tr_pairs, va_pairs, store, layers, *, c_grid=C_GRID,
             backend="torch", select_on="error", se_method="sse", log_rows=None, log=print) -> Probe:
    req_span = subset == "matched"
    if position == "last_answer_token" and not req_span:
        raise ValueError("last_answer_token only exists on the span-available subset")
    tr = [(d, r) for d, r in tr_pairs if usable(r, req_span)]
    va = [(d, r) for d, r in va_pairs if usable(r, req_span)]
    tr_r, va_r = [r for _, r in tr], [r for _, r in va]
    thr_se = fit_se_threshold(np.array([r["semantic_entropy"] for r in tr_r]), se_method)
    if label == "se" and thr_se is None:
        raise ValueError(f"{label}/{trainset}: SE is constant on train; no threshold")
    thr = thr_se if label == "se" else None
    y_tr = targets(tr_r, label, thr)
    y_va_err = error_targets(va_r)
    # val SE-label target (for the no-gold selection variant), always with the train-fit threshold
    y_va_se = targets(va_r, "se", thr_se) if thr_se is not None else np.zeros(len(va_r), int)
    if not 0 < y_tr.sum() < len(y_tr):
        raise ValueError(f"{label}/{trainset}/{position}: train target has one class")
    pos_rate = float(y_tr.mean())
    if label == "se" and min(pos_rate, 1 - pos_rate) < 0.15:
        log(f"[warn] {trainset} SE threshold {thr:.3f} leaves {min(pos_rate, 1 - pos_rate):.0%} in one class")
    Htr, Hva = stack(store, "train", position, tr), stack(store, "val", position, va)
    cell = f"{label}|{trainset}|{position}|{subset}"
    best = None
    for li, layer in enumerate(layers):
        Xtr, Xva = Htr[:, li].astype(np.float64), Hva[:, li].astype(np.float64)
        mean, scale = Xtr.mean(0), Xtr.std(0)
        scale[scale < 1e-8] = 1.0                                  # constant features (e.g. layer 0 dims)
        Ztr, Zva = (Xtr - mean) / scale, (Xva - mean) / scale
        for C in c_grid:
            coef, b = _fit_lr(Ztr, y_tr, C, backend)
            s = Zva @ coef + b
            auc_err, auc_se = safe_auc(y_va_err, s), safe_auc(y_va_se, s)
            if log_rows is not None:
                log_rows.append({"cell": cell, "label": label, "trainset": trainset, "position": position,
                                 "subset": subset, "layer": layer, "C": C, "val_auroc_error": auc_err,
                                 "val_auroc_se": auc_se, "n_train": len(tr), "n_val": len(va),
                                 "train_auroc": safe_auc(y_tr, Ztr @ coef + b)})
            key = auc_err if select_on == "error" else auc_se
            if best is None or key > best[0]:
                best = (key, li, layer, C, mean, scale, coef, b, auc_err, auc_se)
    _, li, layer, C, mean, scale, coef, b, auc_err, auc_se = best
    log(f"[probe] {cell:52s} layer {layer:2d} C {C:g}  val err-AUROC {auc_err:.3f}  "
        f"(n_tr {len(tr)}, n_va {len(va)}, pos {pos_rate:.2f}{'' if thr is None else f', thr {thr:.3f}'})")
    return Probe(cell, label, trainset, position, subset, layer, li, C, thr, mean, scale, coef, b,
                 auc_err, auc_se, len(tr), len(va), pos_rate, [r["id"] for r in tr_r], backend, select_on)


# --------------------------------------------------------------------------- grid
def train_all(labels_dir: Path, hidden_dir: Path, out_dir: Path, *, trainsets=TRAIN_SOURCES + ("mixed",),
              cells=DEFAULT_POSITIONS, label_kinds=LABELS, backend="torch", select_on="error",
              se_method="sse", mix_seed=42, extra_mix_seeds=(), c_grid=C_GRID, log=print) -> list[Probe]:
    labels_dir, out_dir = Path(labels_dir), Path(out_dir)
    if (out_dir / "FROZEN.json").exists():
        raise RuntimeError(f"{out_dir} is frozen; train into a new directory instead of overwriting")
    labels = {(ds, sp): load_labels(find_file(labels_dir, ds, sp, ".jsonl")) for ds in TRAIN_SOURCES
              for sp in ("train", "val") if find_file(labels_dir, ds, sp, ".jsonl").exists()}
    missing = [(ds, sp) for ds in TRAIN_SOURCES for sp in ("train", "val") if (ds, sp) not in labels]
    needed = {t for t in trainsets if t in TRAIN_SOURCES} | (set(TRAIN_SOURCES) if any(
        t.startswith("mixed") for t in trainsets) else set())
    if any(ds in needed for ds, _ in missing):
        raise FileNotFoundError(f"missing label files for {missing} in {labels_dir}")
    store = HiddenStore(hidden_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, probes = [], []
    conds = [(t, mix_seed) for t in trainsets] + [(f"mixed_s{s}", s) for s in extra_mix_seeds]
    for trainset, seed in conds:
        tr_pairs = condition_records(labels, trainset, "train", seed)
        va_pairs = condition_records(labels, trainset, "val", seed)
        ds0 = tr_pairs[0][0]
        layers = store.layers(ds0, "train")
        for label in label_kinds:
            for position, subset in cells:
                p = fit_cell(label, trainset, position, subset, tr_pairs, va_pairs, store, layers, c_grid=c_grid,
                             backend=backend, select_on=select_on, se_method=se_method, log_rows=rows, log=log)
                probes.append(p)
                with open(out_dir / f"probe_{label}_{trainset}_{position}_{subset}.pkl", "wb") as f:
                    pickle.dump(p, f)
    with open(out_dir / "selection_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = [{k: getattr(p, k) for k in ("cell", "layer", "C", "se_threshold", "val_auroc_error", "val_auroc_se",
                                           "n_train", "n_val", "train_pos_rate")} for p in probes]
    (out_dir / "selected.json").write_text(json.dumps(summary, indent=1))
    return probes


def freeze(out_dir: Path) -> dict:
    """Gate 5: hash every probe file. After this, test scoring is allowed and retraining is not."""
    out_dir = Path(out_dir)
    files = sorted(out_dir.glob("probe_*.pkl"))
    if not files:
        raise RuntimeError("no probes to freeze")
    frozen = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    frozen["selection_log.csv"] = hashlib.sha256((out_dir / "selection_log.csv").read_bytes()).hexdigest()
    (out_dir / "FROZEN.json").write_text(json.dumps(frozen, indent=1))
    return frozen


def load_frozen(out_dir: Path) -> list[Probe]:
    out_dir = Path(out_dir)
    fz = out_dir / "FROZEN.json"
    if not fz.exists():
        raise RuntimeError("probes are not frozen yet; run freeze() before touching any test set")
    frozen = json.loads(fz.read_text())
    probes = []
    for name, h in frozen.items():
        if not name.startswith("probe_"):
            continue
        b = (out_dir / name).read_bytes()
        if hashlib.sha256(b).hexdigest() != h:
            raise RuntimeError(f"{name} changed after freezing")
        probes.append(pickle.loads(b))
    return probes


def score_frozen(out_dir: Path, labels_dir: Path, hidden_dir: Path, test_sets: list[tuple[str, str]]) -> list[dict]:
    """Long-format rows (id, test_set, method, score, error) for outputs/scores.parquet.

    Only records with non-null correct are written. A position-specific probe writes no
    row where its position is missing (null span / empty response), so Stage 5 should
    intersect ids across the methods it compares (or use the matched subset throughout).
    """
    probes = load_frozen(out_dir)
    store = HiddenStore(hidden_dir)
    rows = []
    for ds, split in test_sets:
        recs = {r["id"]: r for r in load_labels(find_file(labels_dir, ds, split, ".jsonl"))}
        z = np.load(find_file(hidden_dir, ds, split, ".npz"), allow_pickle=False)
        ids = z["ids"].tolist()
        test_set = ds if split == "test" else f"{ds}_{split}"
        for p in probes:
            if p.trainset.startswith("mixed_s"):
                continue
            valid = z[f"valid_{p.position}"]
            s = p.score(z[p.position])
            for i, x in enumerate(ids):
                r = recs.get(x)
                if r is None or r.get("correct") is None or not valid[i]:
                    continue
                if p.subset == "matched" and r.get("answer_span") is None:
                    continue
                rows.append({"id": x, "test_set": test_set, "method": f"probe|{p.cell}", "score": float(s[i]),
                             "error": 1 - int(r["correct"])})
    return rows


def parity_check(Z_tr, y_tr, Z_va, y_va, C=1e-2) -> dict:
    """Our torch LBFGS loop vs. sklearn on one cell: AUROC should match within 0.005."""
    a = {}
    for be in ("sklearn", "torch"):
        coef, b = _fit_lr(Z_tr, y_tr, C, be)
        a[be] = safe_auc(y_va, Z_va @ coef + b)
    a["abs_diff"] = abs(a["sklearn"] - a["torch"])
    a["ok"] = a["abs_diff"] < 0.005
    return a
