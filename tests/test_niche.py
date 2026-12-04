import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
from sigalt_niche import ellipsoids, hypervolume, overlap  # noqa: E402


def two_clusters(seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal([-2, 0, 0], 0.4, (80, 3))
    b = rng.normal([2, 0.5, 0], 0.4, (80, 3))
    df = pd.DataFrame(np.r_[a, b], columns=["t", "c", "n"])
    df["group"] = ["A"] * 80 + ["B"] * 80
    bg = pd.DataFrame(rng.uniform(-4, 4, (4000, 3)), columns=["t", "c", "n"])
    return df, bg


def test_ellipsoid_basics():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.multivariate_normal([0, 0], [[1, 0], [0, 4]], 5000), columns=["x", "y"])
    e = ellipsoids.fit_ellipsoid(X, ["x", "y"], level=0.95)
    assert abs(e.inside(X).mean() - 0.95) < 0.03
    assert e.volume() == pytest.approx(np.pi * 1 * 2 * 5.991, rel=0.1)  # π·a·b·χ²
    assert e.suitability([[0, 0]])[0] > e.suitability([[3, 0]])[0]


def test_selection_and_groups():
    df, bg = two_clusters()
    t = ellipsoids.select_variables(df, bg, ["t", "c", "n"], dims=(2, 3), n_partitions=3, n_boot=50)
    assert {"auc", "omission", "meets_criteria"} <= set(t.columns) and len(t) == 4
    g = ellipsoids.group_ellipsoids(df, ["t", "c"], "group")
    ov = ellipsoids.overlap_mc(g, 50_000)
    assert ov.jaccard.iloc[0] < 0.05
    single = ellipsoids.fit_ellipsoid(df, ["t", "c"], robust=False)
    assert abs(single.center[0]) < 0.5  # centroid falls in the empty gap between clusters


def test_hypervolume_gap():
    df, _ = two_clusters()
    # Silverman's rule uses the overall SD, so it over-smooths bimodal clouds; a smaller
    # bandwidth reveals the gap (the reason for bandwidth_sensitivity).
    hv = hypervolume.Hypervolume.fit(df, ["t", "c"], bw_factor=0.5)
    a = df[df.group == "A"][["t", "c"]].mean()
    b = df[df.group == "B"][["t", "c"]].mean()
    prof = hypervolume.density_profile(hv, a, b)
    assert prof.inside.iloc[0] and prof.inside.iloc[-1] and not prof.inside.iloc[50]
    ha = hypervolume.Hypervolume.fit(df[df.group == "A"], ["t", "c"])
    assert hypervolume.overlap(ha, ha)["jaccard"] == pytest.approx(1)


def test_broennimann_overlap():
    rng = np.random.default_rng(2)
    bg_a = pd.DataFrame(rng.normal([0, 0, 0], 1, (2000, 3)), columns=["v1", "v2", "v3"])
    bg_b = pd.DataFrame(rng.normal([0.5, 0, 0], 1, (2000, 3)), columns=["v1", "v2", "v3"])
    occ_a = pd.DataFrame(rng.normal([1, 0, 0], 0.3, (100, 3)), columns=["v1", "v2", "v3"])
    same, _ = overlap.niche_overlap(occ_a, occ_a.copy(), bg_a, bg_a.copy(), ["v1", "v2", "v3"], reps=20)
    assert same["D"] == pytest.approx(1)
    occ_b = pd.DataFrame(rng.normal([-1.5, 0, 0], 0.3, (100, 3)), columns=["v1", "v2", "v3"])
    diff, load = overlap.niche_overlap(occ_a, occ_b, bg_a, bg_b, ["v1", "v2", "v3"], reps=30)
    assert diff["D"] < 0.2 and diff["equivalence_p_lower"] < 0.05
    assert load.shape == (3, 2)
