"""Probe training diagnostics (Jenny), the evidence the TA asked for on the milestone.

Everything here runs on train/val only. With no val split (the 50-record pilot), every
function is evaluated with stratified K-fold CV over the train file and the held-out
scores are pooled across folds. With train and val, there is one "fold": (train, val).

    bug checks   label direction, token positions (see scripts/), scaling, layer x C sweep
    c_sweep      train vs. val AUROC at every C (overfitting)
    learning     val AUROC as the training set grows
    overfit_tiny the probe must fit a tiny training set perfectly, else there is a bug
    stacking     LR(logit features) vs. LR(probe score + logit features)
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold

from halugen.probes import _fit_lr, safe_auc

C_GRID_WIDE = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2)


# --------------------------------------------------------------------------- basics
def standardize(Xtr, *others):
    """StandardScaler fit on the training rows only."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return [(Xtr - mu) / sd] + [(X - mu) / sd for X in others]


def folds(y, n_val=None, k=5, seed=42):
    """[(train_idx, val_idx)]. If n_val is given, rows [-n_val:] are the val split (one fold)."""
    n = len(y)
    if n_val:
        return [(np.arange(n - n_val), np.arange(n - n_val, n))]
    k = min(k, int(np.bincount(y).min()))
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(n), y))


def fit_scores(Xtr, ytr, Xva, C, backend="sklearn", scale=True):
    if scale:
        Xtr, Xva = standardize(Xtr, Xva)
    w, b = _fit_lr(Xtr, ytr, C, backend)
    return Xtr @ w + b, Xva @ w + b


def pooled(X, y, splits, C, backend="sklearn", scale=True):
    """Pooled held-out AUROC and mean train AUROC over the splits."""
    s_va, tr_auc, idx = [], [], []
    for tr, va in splits:
        a, b = fit_scores(X[tr], y[tr], X[va], C, backend, scale)
        tr_auc.append(safe_auc(y[tr], a))
        s_va.append(b)
        idx.append(va)
    idx = np.concatenate(idx)
    return safe_auc(y[idx], np.concatenate(s_va)), float(np.nanmean(tr_auc))


# --------------------------------------------------------------------------- bug checks
def check_label_direction(recs, y):
    """Bug check 1: the probe target must be the ERROR label 1 - correct."""
    expected = np.array([1 - int(r["correct"]) for r in recs])
    return {"target_is_error": bool((np.asarray(y) == expected).all()), "error_rate": float(expected.mean())}


def check_scaling(H, y, splits, layer_idx, C=1e-2, backend="sklearn"):
    """Bug check 3: raw activation scale, and held-out AUROC with vs. without standardization."""
    X = H[:, layer_idx].astype(np.float64)
    return {"raw_feature_std_min": float(X.std(0).min()), "raw_feature_std_max": float(X.std(0).max()),
            "raw_abs_max": float(np.abs(X).max()),
            "auroc_scaled": pooled(X, y, splits, C, backend, True)[0],
            "auroc_unscaled": pooled(X, y, splits, C, backend, False)[0]}


def layer_c_sweep(H, y, splits, layers, c_grid=C_GRID_WIDE, backend="sklearn"):
    """Bug check 4: held-out AUROC for every saved layer x C."""
    rows = []
    for li, layer in enumerate(layers):
        X = H[:, li].astype(np.float64)
        for C in c_grid:
            va, tr = pooled(X, y, splits, C, backend)
            rows.append({"layer": int(layer), "C": C, "val_auroc": va, "train_auroc": tr})
    return rows


def best(rows):
    r = max(rows, key=lambda r: (np.nan_to_num(r["val_auroc"], nan=-1), -r["C"]))
    return r["layer"], r["C"]


# --------------------------------------------------------------------------- training evidence
def learning_curve(X, y, splits, C, sizes, repeats=5, seed=0, backend="sklearn"):
    """Val AUROC as the training set grows. Subsamples (stratified) each fold's train rows."""
    rng = np.random.default_rng(seed)
    out = []
    for n in sizes:
        va_aucs, tr_aucs = [], []
        for _ in range(repeats):
            s_all, idx_all, tr_r = [], [], []
            for tr, va in splits:
                if n > len(tr):
                    break
                sub = _strat_subsample(tr, y, n, rng)
                a, b = fit_scores(X[sub], y[sub], X[va], C, backend)
                tr_r.append(safe_auc(y[sub], a))
                s_all.append(b)
                idx_all.append(va)
            if len(s_all) < len(splits):
                break
            idx = np.concatenate(idx_all)
            va_aucs.append(safe_auc(y[idx], np.concatenate(s_all)))
            tr_aucs.append(np.nanmean(tr_r))
        if va_aucs:
            out.append({"n_train": int(n), "val_auroc_mean": float(np.mean(va_aucs)),
                        "val_auroc_std": float(np.std(va_aucs)), "train_auroc_mean": float(np.mean(tr_aucs))})
    return out


def shuffled_control(X, y, splits, C, repeats=10, seed=0, backend="sklearn"):
    """Control: refit with the TRAIN labels randomly permuted (val labels untouched).
    Held-out AUROC should be ~0.5; a clearly higher value means leakage or a bug."""
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(repeats):
        s_all, idx_all = [], []
        for tr, va in splits:
            y_perm = y.copy()
            y_perm[tr] = rng.permutation(y[tr])
            _, b = fit_scores(X[tr], y_perm[tr], X[va], C, backend)
            s_all.append(b)
            idx_all.append(va)
        idx = np.concatenate(idx_all)
        aucs.append(safe_auc(y[idx], np.concatenate(s_all)))
    return {"C": C, "repeats": repeats, "val_auroc_mean": float(np.mean(aucs)),
            "val_auroc_std": float(np.std(aucs)), "val_aurocs": [float(a) for a in aucs],
            "ok": bool(abs(np.mean(aucs) - 0.5) < 0.1)}


def _strat_subsample(idx, y, n, rng):
    idx = np.asarray(idx)
    pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
    k_pos = int(np.clip(round(n * len(pos) / len(idx)), 1, len(pos)))
    k_neg = min(n - k_pos, len(neg))
    return np.concatenate([rng.choice(pos, k_pos, replace=False), rng.choice(neg, k_neg, replace=False)])


def overfit_tiny(X, y, n=20, C=1e2, seed=0, backend="sklearn"):
    """Sanity check from the practical-tips handout: a weakly regularized probe must reach
    train AUROC 1.0 and train accuracy 1.0 on a tiny set (n << 4096 features)."""
    rng = np.random.default_rng(seed)
    sub = _strat_subsample(np.arange(len(y)), y, min(n, len(y)), rng)
    Z, = standardize(X[sub].astype(np.float64))
    w, b = _fit_lr(Z, y[sub], C, backend)
    s = Z @ w + b
    return {"n": int(len(sub)), "C": C, "train_auroc": safe_auc(y[sub], s),
            "train_acc": float(((s > 0).astype(int) == y[sub]).mean()), "ok": bool(safe_auc(y[sub], s) == 1.0)}


# --------------------------------------------------------------------------- baselines + stacking
LOGIT_FEATURES = ("lp_mean", "lp_min", "lp_sum", "lp_last", "n_tokens")


def logit_features(gen: dict, eos_id: int) -> np.ndarray:
    """Log-prob features of the greedy answer (trailing </s> dropped, same as stage 3)."""
    ids, lp = gen["greedy_token_ids"], gen["greedy_token_logprobs"]
    if ids and ids[-1] == eos_id:
        lp = lp[:-1]
    lp = np.asarray(lp, float) if len(lp) else np.zeros(1)
    return np.array([lp.mean(), lp.min(), lp.sum(), lp[-1], len(lp)])


def baselines_and_stacking(X, y, F, splits, C, inner_k=5, backend="sklearn", seed=42):
    """Pooled held-out AUROC for:
        probe          LR on the hidden state (layer/C fixed beforehand)
        -lp_mean, -lp_min   single log-prob scores (no training)
        logit_lr       LR on the 5 log-prob features
        probe+logit    LR on [probe score, log-prob features]; the probe score on the
                       stacker's training rows is out-of-fold (inner CV), so it is honest.
    If probe+logit beats logit_lr, the hidden states carry information the log-probs don't."""
    keys = ("probe", "-lp_mean", "-lp_min", "logit_lr", "probe+logit")
    S = {k: [] for k in keys}
    idx = []
    for tr, va in splits:
        _, p_va = fit_scores(X[tr], y[tr], X[va], C, backend)
        p_tr = np.zeros(len(tr))
        for itr, iva in folds(y[tr], k=inner_k, seed=seed):
            _, p_tr[iva] = fit_scores(X[tr][itr], y[tr][itr], X[tr][iva], C, backend)
        _, l_va = fit_scores(F[tr], y[tr], F[va], 1.0, "sklearn")
        G_tr, G_va = np.column_stack([p_tr, F[tr]]), np.column_stack([p_va, F[va]])
        _, st_va = fit_scores(G_tr, y[tr], G_va, 1.0, "sklearn")
        S["probe"].append(p_va)
        S["-lp_mean"].append(-F[va, 0])
        S["-lp_min"].append(-F[va, 1])
        S["logit_lr"].append(l_va)
        S["probe+logit"].append(st_va)
        idx.append(va)
    idx = np.concatenate(idx)
    return {k: safe_auc(y[idx], np.concatenate(v)) for k, v in S.items()} | {"n_heldout": int(len(idx))}


def nested_probe_auroc(H, y, splits, layers, c_grid=C_GRID_WIDE, inner_k=5, backend="sklearn", seed=42):
    """Honest held-out AUROC when there is no separate val split: layer and C are chosen
    by inner CV on each outer training fold only. Without this, picking the best of
    len(layers) x len(c_grid) settings on 45 records reports ~0.8 AUROC even on noise."""
    s_all, idx, picks = [], [], []
    for tr, va in splits:
        inner = folds(y[tr], k=inner_k, seed=seed)
        rows = layer_c_sweep(H[tr], y[tr], inner, layers, c_grid, backend)
        layer, C = best(rows)
        li = list(layers).index(layer)
        _, s = fit_scores(H[tr][:, li].astype(np.float64), y[tr], H[va][:, li].astype(np.float64), C, backend)
        s_all.append(s)
        idx.append(va)
        picks.append({"layer": layer, "C": C})
    idx = np.concatenate(idx)
    return {"auroc": safe_auc(y[idx], np.concatenate(s_all)), "picks": picks}
