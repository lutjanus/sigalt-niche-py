"""Spatial cross-validation and evaluation metrics for presence–background models."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def block_folds(x, y, block_size, k=4, seed=42):
    """Assign points to k folds by spatial blocks of `block_size` (map units).

    Blocks are shuffled and dealt to folds so that each fold holds whole blocks.
    Use the same call (same seed, same block size) for presences and background so a
    block's presences and background fall in the same fold.
    """
    bx = np.floor(np.asarray(x) / block_size).astype(int)
    by = np.floor(np.asarray(y) / block_size).astype(int)
    key = bx.astype(np.int64) * 1_000_003 + by
    blocks = np.unique(key)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(blocks), np.arange(len(blocks)) % k))
    return np.array([fold_of[v] for v in key])


def block_folds_joint(xp, yp, xb, yb, block_size, k=4, seed=42):
    """Folds for presences and background from one shared block assignment."""
    f = block_folds(np.r_[xp, xb], np.r_[yp, yb], block_size, k, seed)
    return f[:len(xp)], f[len(xp):]


def auc(pres, bg):
    """ROC AUC of presence vs background scores (Mann–Whitney formulation)."""
    pres, bg = np.asarray(pres, float), np.asarray(bg, float)
    r = rankdata(np.r_[pres, bg])
    return (r[:len(pres)].sum() - len(pres) * (len(pres) + 1) / 2) / (len(pres) * len(bg))


def threshold(train_pres, rule="p10", bg=None):
    """Threshold from training presences: 'mtp' (minimum), 'p10' (10th percentile),
    'p5', or 'maxsss' (max sensitivity + specificity, needs bg)."""
    p = np.sort(np.asarray(train_pres, float))
    if rule == "mtp":
        return p[0]
    if rule.startswith("p"):
        return np.quantile(p, float(rule[1:]) / 100)
    if rule == "maxsss":
        bg = np.sort(np.asarray(bg, float))
        cand = np.unique(np.r_[p, bg])
        sens = 1 - np.searchsorted(p, cand, side="left") / len(p)
        spec = np.searchsorted(bg, cand, side="left") / len(bg)
        return cand[np.argmax(sens + spec)]
    raise ValueError(rule)


def omission(test_pres, thr):
    return float((np.asarray(test_pres) < thr).mean())


def partial_roc(test_pres, bg, E=0.05, n_boot=500, frac=0.5, seed=42):
    """Partial ROC (Peterson et al. 2008). Returns (mean AUC ratio, p-value).

    x = proportion of background (area) predicted suitable; y = sensitivity.
    Only the part of the curve with omission ≤ E is integrated and divided by the
    random expectation over the same x range. p = share of bootstrap ratios ≤ 1.
    """
    rng = np.random.default_rng(seed)
    tp, bg = np.asarray(test_pres, float), np.sort(np.asarray(bg, float))
    m = max(1, int(round(len(tp) * frac)))
    ratios = []
    for _ in range(n_boot):
        s = rng.choice(tp, m, replace=True)
        s = np.sort(s)
        th = np.unique(np.r_[s, bg])[::-1]
        sens = 1 - np.searchsorted(s, th, side="left") / m
        area = 1 - np.searchsorted(bg, th, side="left") / len(bg)
        keep = sens >= 1 - E
        if keep.sum() < 2:
            continue
        a, se = np.r_[area[keep], 1.0], np.r_[sens[keep], 1.0]
        o = np.argsort(a)
        a, se = a[o], se[o]
        x0 = a[0]
        pa = np.trapezoid(se, a) if hasattr(np, "trapezoid") else np.trapz(se, a)
        null = (1 - x0 ** 2) / 2
        if null > 0:
            ratios.append(pa / null)
    ratios = np.array(ratios)
    if len(ratios) == 0:
        return np.nan, np.nan
    return float(ratios.mean()), float((ratios <= 1).mean())


def evaluate(train_pres, test_pres, test_bg, thr_rule="p10", bg_all=None):
    thr = threshold(train_pres, thr_rule, bg_all)
    ratio, p = partial_roc(test_pres, test_bg)
    return {"auc_test": auc(test_pres, test_bg), f"omission_{thr_rule}": omission(test_pres, thr),
            "proc_ratio": ratio, "proc_p": p}
