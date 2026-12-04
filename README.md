# sigalt-niche-py

*[Leer en español](README.es.md)* · R version: [sigalt-niche-r](https://github.com/lutjanus/sigalt-niche-r)

**Ecological niche shape and overlap: ellipsoids, kernel hypervolumes and Broennimann tests**

Minimum-volume (robust) ellipsoid niche models with ntbox-style variable selection (partial ROC, omission, AUC), one ellipsoid per group with Monte Carlo volumetric overlap, Gaussian kernel hypervolumes with gap profiles and bandwidth sensitivity, and environmental-space overlap (Schoener's D) with equivalence and similarity tests.

## Installation

```bash
git clone https://github.com/lutjanus/sigalt-niche-py.git
cd sigalt-niche-py
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e .
```

## Usage

```bash
python -m sigalt_niche.overlap occ.csv bg.csv --group region --a gulf --b tropic --vars sst_min sst_max chl_mean --reps 100
```

```python
from sigalt_niche import ellipsoids, hypervolume
bg_z, pres_z = ellipsoids.standardize(bg, pres)              # z-scores relative to M
table = ellipsoids.select_variables(pres_z, bg_z, variables, dims=(3, 4, 5))
groups = ellipsoids.group_ellipsoids(pres_z, ["sst_min", "sst_max", "cloud"], "region")
print(ellipsoids.overlap_mc(groups))
print(hypervolume.bandwidth_sensitivity(pres_z, ["sst_min", "sst_max"], "region"))
```

Every command shows all its options with `--help`.

## Notes

- The R version does the same calculations; on identical inputs both give the same numbers (random steps match in distribution, not draw by draw).
- Standardise variables against the background of the accessible area before fitting.
- An ellipsoid assumes one symmetric, unimodal response; if presences form clusters its centroid can fall in empty environmental space. Check with group ellipsoids and the kernel hypervolume before using distance to the centroid as an optimum.
- Silverman's bandwidth over-smooths multimodal clouds; use `bandwidth_sensitivity` to test whether a gap is robust.

## Tests

```bash
pip install -e ".[dev]"
pytest -q   # synthetic data only
```

## Related repositories

[computer vision](https://github.com/lutjanus/sigalt-vision-py), [species distribution](https://github.com/lutjanus/sigalt-sdm-py) · [R](https://github.com/lutjanus/sigalt-sdm-r), [habitats](https://github.com/lutjanus/sigalt-habitats-py) · [R](https://github.com/lutjanus/sigalt-habitats-r), [3D meshes](https://github.com/lutjanus/sigalt-mesh3d-py) · [R](https://github.com/lutjanus/sigalt-mesh3d-r), [statistics](https://github.com/lutjanus/sigalt-stats-py) · [R](https://github.com/lutjanus/sigalt-stats-r), [Monte Carlo economics](https://github.com/lutjanus/sigalt-econ-py) · [R](https://github.com/lutjanus/sigalt-econ-r)

## Citation and licence

MIT licence. Cite this software as in [CITATION.cff](CITATION.cff) (add the Zenodo DOI after the first release), together with the methods you used: Osorio-Olvera et al. (2020) for ntbox; Qiao et al. (2016) for NicheA; Blonder et al. (2014) for hypervolumes; Broennimann et al. (2012) for niche overlap tests.
