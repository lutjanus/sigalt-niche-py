"""Gaussian kernel hypervolumes (Blonder et al. 2014-style), a non-convex niche shape.

Unlike an ellipsoid, a kernel hypervolume can have several cores and holes, so it
shows whether presences form one cloud or separate clusters in environmental space.
Work with standardised variables (see ellipsoids.standardize).

* `Hypervolume.fit` — product-Gaussian KDE with per-axis Silverman bandwidth × factor;
  the boundary is the density level enclosing `quantile` (e.g. 95 %) of the mass.
* `volume`, `contains`, `overlap` (Jaccard / Sørensen) by Monte Carlo.
* `density_profile` — density along the segment between two centroids: a dip below
  the boundary level indicates a gap between clusters.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def silverman(X):
    n, d = X.shape
    sd = X.std(0, ddof=1)
    return sd * (4 / ((d + 2) * n)) ** (1 / (d + 4))


@dataclass
class Hypervolume:
    data: np.ndarray
    bw: np.ndarray
    level: float = None
    variables: list = None

    @classmethod
    def fit(cls, df, variables, bw_factor=1.0, quantile=0.95, n_mc=20_000, seed=42):
        X = df[variables].to_numpy(float)
        hv = cls(X, silverman(X) * bw_factor, None, list(variables))
        rng = np.random.default_rng(seed)
        S = X[rng.integers(0, len(X), n_mc)] + rng.normal(0, 1, (n_mc, X.shape[1])) * hv.bw
        hv.level = float(np.quantile(hv.density(S), 1 - quantile))
        return hv

    def density(self, P, chunk=5000):
        P = np.asarray(P, float)
        out = np.empty(len(P))
        norm = len(self.data) * np.prod(self.bw) * (2 * np.pi) ** (self.data.shape[1] / 2)
        for i in range(0, len(P), chunk):
            Z = (P[i:i + chunk, None, :] - self.data[None]) / self.bw
            out[i:i + chunk] = np.exp(-0.5 * (Z ** 2).sum(-1)).sum(1) / norm
        return out

    def contains(self, P):
        return self.density(P) >= self.level

    def bounds(self, pad=3.0):
        return self.data.min(0) - pad * self.bw, self.data.max(0) + pad * self.bw

    def volume(self, n=100_000, seed=42):
        lo, hi = self.bounds()
        U = np.random.default_rng(seed).uniform(lo, hi, (n, len(lo)))
        return float(self.contains(U).mean() * np.prod(hi - lo))


def overlap(a, b, n=100_000, seed=42):
    lo = np.minimum(a.bounds()[0], b.bounds()[0])
    hi = np.maximum(a.bounds()[1], b.bounds()[1])
    U = np.random.default_rng(seed).uniform(lo, hi, (n, len(lo)))
    A, B = a.contains(U), b.contains(U)
    inter, union = (A & B).sum(), (A | B).sum()
    return {"jaccard": inter / union if union else 0, "sorensen": 2 * inter / (A.sum() + B.sum()) if (A.sum() + B.sum()) else 0,
            "a_in_b": inter / A.sum() if A.sum() else 0, "b_in_a": inter / B.sum() if B.sum() else 0,
            "vol_a": A.mean() * np.prod(hi - lo), "vol_b": B.mean() * np.prod(hi - lo)}


def density_profile(hv, p0, p1, n=101):
    t = np.linspace(0, 1, n)
    P = np.asarray(p0)[None] + t[:, None] * (np.asarray(p1) - np.asarray(p0))[None]
    d = hv.density(P)
    return pd.DataFrame({"t": t, "density": d, "inside": d >= hv.level})


def bandwidth_sensitivity(df, variables, groups_col, factors=(1.0, 0.75, 0.5), quantile=0.95):
    """Does a group separate from the rest as the bandwidth shrinks? (robustness check)"""
    rows = []
    for f in factors:
        hvs = {g: Hypervolume.fit(d, variables, f, quantile) for g, d in df.groupby(groups_col) if len(d) > len(variables) + 1}
        names = list(hvs)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                rows.append({"bw_factor": f, "a": a, "b": b, **overlap(hvs[a], hvs[b], 50_000)})
    return pd.DataFrame(rows)
