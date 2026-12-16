"""Diagnostics on synthetic features with a planted signal in one layer (CPU, seconds)."""
import numpy as np

from halugen import diagnostics as DG


def _data(n=160, L=3, D=40, seed=0):
    rng = np.random.default_rng(seed)
    H = rng.normal(size=(n, L, D)) * 30            # unscaled, like raw activations
    y = (H[:, 1, 0] / 30 + 0.5 * rng.normal(size=n) > 0).astype(int)
    lp = -np.abs(rng.normal(size=n)) - 0.8 * y     # log-probs carry some signal too
    F = np.column_stack([lp, lp - .5, lp * 3, lp, np.full(n, 3.0)])
    return H, y, F


def test_label_direction():
    recs = [{"correct": 1}, {"correct": 0}]
    assert DG.check_label_direction(recs, [0, 1])["target_is_error"]
    assert not DG.check_label_direction(recs, [1, 0])["target_is_error"]


def test_sweep_picks_signal_layer_and_beats_chance():
    H, y, _ = _data()
    sp = DG.folds(y)
    rows = DG.layer_c_sweep(H, y, sp, [0, 2, 4], c_grid=(1e-2, 1.0))
    layer, C = DG.best(rows)
    assert layer == 2
    assert max(r["val_auroc"] for r in rows) > 0.8


def test_val_split_mode_is_one_fold():
    y = np.array([0, 1] * 30)
    (tr, va), = DG.folds(y, n_val=20)
    assert len(va) == 20 and va[0] == 40


def test_overfit_tiny_and_learning_curve():
    H, y, _ = _data()
    X = H[:, 1]
    assert DG.overfit_tiny(X, y, n=20)["ok"]
    lc = DG.learning_curve(X, y, DG.folds(y, n_val=60), 1.0, [20, 60, 100], repeats=2)
    assert [r["n_train"] for r in lc] == [20, 60, 100]
    assert lc[-1]["val_auroc_mean"] > 0.7


def test_stacking_keys():
    H, y, F = _data()
    r = DG.baselines_and_stacking(H[:, 1], y, F, DG.folds(y, n_val=60), 1.0)
    assert set(r) >= {"probe", "-lp_mean", "logit_lr", "probe+logit"}
    assert r["probe+logit"] > r["logit_lr"]        # the planted hidden-state signal adds information


def test_logit_features_drop_eos():
    g = {"greedy_token_ids": [5, 6, 2], "greedy_token_logprobs": [-1.0, -3.0, -0.01]}
    f = DG.logit_features(g, eos_id=2)
    assert f[0] == -2.0 and f[1] == -3.0 and f[4] == 2


def test_nested_cv_is_near_chance_on_noise():
    rng = np.random.default_rng(1)
    H, y = rng.normal(size=(60, 4, 30)), np.array([0, 1, 0] * 20)
    r = DG.nested_probe_auroc(H, y, DG.folds(y), [0, 1, 2, 3], c_grid=(1e-2, 1.0, 1e2))
    assert 0.25 < r["auroc"] < 0.75 and len(r["picks"]) == 5


def test_shuffled_control_near_half():
    import numpy as np
    from halugen import diagnostics as DG
    rng = np.random.default_rng(0)
    n, d = 400, 20
    y = (rng.random(n) < 0.4).astype(int)
    X = rng.normal(size=(n, d)) + 1.5 * y[:, None] * (np.arange(d) < 3)   # real signal in 3 dims
    splits = DG.folds(y, n_val=100)
    real, _ = DG.pooled(X, y, splits, 1.0)
    ctrl = DG.shuffled_control(X, y, splits, 1.0, repeats=5)
    assert real > 0.9
    assert abs(ctrl["val_auroc_mean"] - 0.5) < 0.12 and ctrl["ok"]
