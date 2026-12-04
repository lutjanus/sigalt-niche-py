"""Ellipsoid niche models (in the spirit of ntbox / ellipsenm / NicheA).

The niche is represented by a minimum-volume ellipsoid (here approximated with the
Minimum Covariance Determinant, a robust estimator of the same family) containing a
proportion `level` of the occurrences in environmental space. Suitability decreases
with the Mahalanobis distance to the centroid: s = exp(-D²/2).

Functions also cover:
* variable selection over all 3–5D combinations with low correlation, scored with
  partial ROC, omission and AUC on random partitions (ntbox-style protocol);
* one ellipsoid per group (region, lineage, thermal cluster) and their volumetric
  overlap by Monte Carlo.

Caution: an ellipsoid assumes a single, symmetric, unimodal response. If presences form
several clusters, the centroid can fall in an empty part of environmental space — check
with group ellipsoids and the Gaussian hypervolume (hypervolume.py) before using
distance-to-centroid as an "optimum".
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import chi2


@dataclass
class Ellipsoid:
    variables: list
    center: np.ndarray
    cov: np.ndarray
    level: float = 0.975

    @property
    def d(self):
        return len(self.variables)

    @property
    def radius2(self):
        return chi2.ppf(self.level, self.d)

    def mahalanobis2(self, X):
        Z = np.asarray(X, float) - self.center
        return np.einsum("ij,jk,ik->i", Z, np.linalg.pinv(self.cov), Z)

    def suitability(self, X):
        return np.exp(-0.5 * self.mahalanobis2(X))

    def inside(self, X):
        return self.mahalanobis2(X) <= self.radius2

    def volume(self):
        d = self.d
        log_unit = (d / 2) * np.log(np.pi) - gammaln(d / 2 + 1)
        return float(np.exp(log_unit + 0.5 * np.linalg.slogdet(self.cov)[1] + (d / 2) * np.log(self.radius2)))

    def semi_axes(self):
        w, v = np.linalg.eigh(self.cov)
        return np.sqrt(w * self.radius2), v

    def to_dict(self):
        return {"variables": self.variables, "center": self.center.tolist(), "cov": self.cov.tolist(),
                "level": self.level, "volume": self.volume()}


def fit_ellipsoid(df, variables, level=0.975, robust=True, seed=42):
    X = df[variables].to_numpy(float)
    if robust and len(X) > len(variables) + 2:
        from sklearn.covariance import MinCovDet
        support = min(max(level, (len(X) + len(variables) + 1) / (2 * len(X))), 1.0)
        m = MinCovDet(support_fraction=support, random_state=seed).fit(X)
        center, cov = m.location_, m.covariance_
    else:
        center, cov = X.mean(0), np.cov(X, rowvar=False)
    return Ellipsoid(list(variables), center, np.atleast_2d(cov), level)


def low_correlation_sets(df, variables, dims=(3, 4, 5), max_r=0.85):
    cm = df[variables].corr().abs()
    for d in dims:
        for combo in itertools.combinations(variables, d):
            sub = cm.loc[list(combo), list(combo)].to_numpy()
            if (sub[np.triu_indices(d, 1)] < max_r).all():
                yield list(combo)


def select_variables(pres, bg, variables, dims=(3, 4, 5), max_r=0.85, n_partitions=5, train_frac=0.7,
                     level=0.975, E=0.05, n_boot=200, seed=42):
    """Score every low-correlation combination. Returns a table sorted by the ntbox rule:
    significant pROC in all partitions, omission ≤ E, then highest mean AUC."""
    from .evaluation import auc, partial_roc
    rng = np.random.default_rng(seed)
    rows = []
    parts = [rng.permutation(len(pres)) for _ in range(n_partitions)]
    ntr = int(round(train_frac * len(pres)))
    for combo in low_correlation_sets(bg, variables, dims, max_r):
        res = []
        for idx in parts:
            tr, te = pres.iloc[idx[:ntr]], pres.iloc[idx[ntr:]]
            e = fit_ellipsoid(tr, combo, level)
            s_te, s_bg = e.suitability(te[combo]), e.suitability(bg[combo])
            ratio, p = partial_roc(s_te, s_bg, E, n_boot=n_boot)
            res.append({"auc": auc(s_te, s_bg), "proc_ratio": ratio, "proc_p": p,
                        "omission": float((~e.inside(te[combo])).mean()),
                        "prevalence": float(e.inside(bg[combo]).mean())})
        r = pd.DataFrame(res)
        rows.append({"variables": "+".join(combo), "n_vars": len(combo), "auc": r.auc.mean(),
                     "proc_ratio": r.proc_ratio.mean(), "proc_sig_all": bool((r.proc_p < 0.05).all()),
                     "omission": r.omission.mean(), "prevalence": r.prevalence.mean()})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["meets_criteria"] = t.proc_sig_all & (t.omission <= E)
    return t.sort_values(["meets_criteria", "auc"], ascending=[False, False]).reset_index(drop=True)


def group_ellipsoids(pres, variables, group_col, level=0.975, min_n=None):
    min_n = min_n or len(variables) + 2
    return {g: fit_ellipsoid(d, variables, level) for g, d in pres.groupby(group_col) if len(d) >= min_n}


def overlap_mc(ells, n=200_000, seed=42):
    """Pairwise volumetric overlap of ellipsoids by Monte Carlo in their joint bounding box.
    Returns a table with Jaccard, Sørensen and the share of each volume inside the other."""
    rng = np.random.default_rng(seed)
    names = list(ells)
    lo, hi = [], []
    for e in ells.values():
        ax, vec = e.semi_axes()
        ext = np.sqrt(((vec * ax) ** 2).sum(1))
        lo.append(e.center - ext)
        hi.append(e.center + ext)
    lo, hi = np.min(lo, 0), np.max(hi, 0)
    U = rng.uniform(lo, hi, (n, len(lo)))
    box = np.prod(hi - lo)
    ins = {k: ells[k].inside(U) for k in names}
    rows = []
    for a, b in itertools.combinations(names, 2):
        A, B = ins[a], ins[b]
        inter, union = (A & B).sum(), (A | B).sum()
        rows.append({"a": a, "b": b, "jaccard": inter / union if union else 0,
                     "sorensen": 2 * inter / (A.sum() + B.sum()) if (A.sum() + B.sum()) else 0,
                     "a_in_b": inter / A.sum() if A.sum() else 0, "b_in_a": inter / B.sum() if B.sum() else 0,
                     "vol_a_mc": A.mean() * box, "vol_b_mc": B.mean() * box})
    return pd.DataFrame(rows)


def standardize(ref, *others):
    """z-scores using the mean and SD of `ref` (e.g. the background of M)."""
    mu, sd = ref.mean(), ref.std(ddof=0).replace(0, 1)
    return [(d - mu) / sd for d in (ref, *others)]
