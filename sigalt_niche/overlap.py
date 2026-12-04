"""Niche overlap in environmental space (Broennimann et al. 2012 framework, as in ecospat).

1. A PCA calibrated on the environment available in both ranges/groups (backgrounds).
2. Occurrences and backgrounds projected on the first two axes and smoothed on an
   R × R grid with a Gaussian kernel.
3. Occupancy corrected for environment availability: z = occurrence density / environment density.
4. Schoener's D between the two occupancies, and
   * equivalence test: are the two niches identical? (pooled occurrences reshuffled)
   * similarity test: is overlap higher/lower than expected from the environments each
     range offers? (one occupancy randomly shifted within the other range's environment)

Usage
-----
    python -m sigalt_niche.overlap OCC.csv BG.csv --group region --a gulf --b tropic
        --vars sst_min sst_max chl_mean [--reps 100] [--out niche_overlap.csv]

OCC and BG are tables with the environmental variables and a group column
(background rows tagged with the group whose accessible area they come from).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter


def pca_env(bg_all, variables, n=2):
    X = bg_all[variables].to_numpy(float)
    mu, sd = X.mean(0), X.std(0, ddof=0)
    sd[sd == 0] = 1
    Z = (X - mu) / sd
    w, v = np.linalg.eigh(np.cov(Z, rowvar=False))
    o = np.argsort(w)[::-1]
    w, v = w[o], v[:, o]
    proj = lambda df: ((df[variables].to_numpy(float) - mu) / sd) @ v[:, :n]
    return proj, w / w.sum(), pd.DataFrame(v[:, :n], index=variables, columns=[f"PC{i + 1}" for i in range(n)])


class Grid2D:
    def __init__(self, scores, R=100):
        self.lo, self.hi = scores.min(0), scores.max(0)
        pad = 0.05 * (self.hi - self.lo)
        self.lo, self.hi, self.R = self.lo - pad, self.hi + pad, R

    def density(self, pts, sigma=None):
        H, _, _ = np.histogram2d(pts[:, 0], pts[:, 1], bins=self.R, range=[[self.lo[0], self.hi[0]], [self.lo[1], self.hi[1]]])
        sigma = sigma if sigma is not None else max(1.0, self.R * 0.03)
        D = gaussian_filter(H, sigma)
        return D / D.max() if D.max() > 0 else D


def occupancy(occ_scores, bg_scores, grid, sigma=None):
    z_occ = grid.density(occ_scores, sigma)
    z_env = grid.density(bg_scores, sigma)
    z = np.where(z_env > 1e-6, z_occ / np.where(z_env > 0, z_env, 1), 0)
    z = z / z.max() if z.max() > 0 else z
    z[z_env <= 1e-6] = 0
    return z, z_env


def schoener_d(z1, z2):
    p1, p2 = z1 / z1.sum(), z2 / z2.sum()
    return float(1 - 0.5 * np.abs(p1 - p2).sum())


def niche_overlap(occ_a, occ_b, bg_a, bg_b, variables, R=100, reps=100, seed=42):
    proj, explained, loadings = pca_env(pd.concat([bg_a, bg_b]), variables)
    sa, sb, ba, bb = (proj(d) for d in (occ_a, occ_b, bg_a, bg_b))
    grid = Grid2D(np.r_[ba, bb, sa, sb], R)
    za, ea = occupancy(sa, ba, grid)
    zb, eb = occupancy(sb, bb, grid)
    D = schoener_d(za, zb)
    rng = np.random.default_rng(seed)
    pooled = np.r_[sa, sb]
    eq = []
    for _ in range(reps):
        p = rng.permutation(len(pooled))
        eq.append(schoener_d(occupancy(pooled[p[:len(sa)]], ba, grid)[0], occupancy(pooled[p[len(sa):]], bb, grid)[0]))
    sim = []
    for _ in range(reps):  # shift B's occurrences to a random centre within B's environment
        shift = bb[rng.integers(len(bb))] - sb.mean(0)
        sim.append(schoener_d(za, occupancy(sb + shift, bb, grid)[0]))
    eq, sim = np.array(eq), np.array(sim)
    return {"D": D, "equivalence_p_lower": float((eq <= D).mean()),
            "similarity_p_greater": float((sim >= D).mean()), "similarity_p_lower": float((sim <= D).mean()),
            "PC1_explained": explained[0], "PC2_explained": explained[1],
            "env_overlap_cells": float(((ea > 1e-6) & (eb > 1e-6)).sum() / ((ea > 1e-6) | (eb > 1e-6)).sum())}, loadings


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("occ")
    ap.add_argument("bg")
    ap.add_argument("--group", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--vars", nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--R", type=int, default=100)
    ap.add_argument("--out", default=None)
    x = ap.parse_args(argv)
    occ, bg = pd.read_csv(x.occ), pd.read_csv(x.bg)
    sel = lambda d, g: d[d[x.group].astype(str) == g].dropna(subset=x.vars)
    res, load = niche_overlap(sel(occ, x.a), sel(occ, x.b), sel(bg, x.a), sel(bg, x.b), x.vars, x.R, x.reps)
    print(pd.Series(res).round(4).to_string())
    print(load.round(3).to_string())
    if x.out:
        pd.DataFrame([res]).to_csv(x.out, index=False)


if __name__ == "__main__":
    main()
