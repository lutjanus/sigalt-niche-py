# sigalt-niche-py

*[Read in English](README.md)* · Versión en R: [sigalt-niche-r](https://github.com/lutjanus/sigalt-niche-r)

**Forma y traslape del nicho ecológico: elipsoides, hipervolúmenes de kernel y pruebas de Broennimann**

Modelos de nicho con elipsoides de volumen mínimo (robustos) y selección de variables al estilo ntbox (ROC parcial, omisión, AUC), un elipsoide por grupo con traslape volumétrico por Monte Carlo, hipervolúmenes gaussianos con perfiles de huecos y sensibilidad al ancho de banda, y traslape en el espacio ambiental (D de Schoener) con pruebas de equivalencia y similitud.

## Instalación

```bash
git clone https://github.com/lutjanus/sigalt-niche-py.git
cd sigalt-niche-py
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e .
```

## Uso

```bash
python -m sigalt_niche.overlap occ.csv bg.csv --group region --a gulf --b tropic --vars sst_min sst_max chl_mean --reps 100
```

```python
from sigalt_niche import ellipsoids, hypervolume
bg_z, pres_z = ellipsoids.standardize(bg, pres)              # puntajes z respecto a M
table = ellipsoids.select_variables(pres_z, bg_z, variables, dims=(3, 4, 5))
groups = ellipsoids.group_ellipsoids(pres_z, ["sst_min", "sst_max", "cloud"], "region")
print(ellipsoids.overlap_mc(groups))
print(hypervolume.bandwidth_sensitivity(pres_z, ["sst_min", "sst_max"], "region"))
```

Cada comando muestra todas sus opciones con `--help`.

## Notas

- La versión en R hace los mismos cálculos; con los mismos datos ambas dan las mismas cifras (los pasos aleatorios coinciden en distribución, no valor por valor).
- Estandariza las variables respecto al fondo del área accesible antes de ajustar.
- Un elipsoide supone una respuesta única, simétrica y unimodal; si las presencias forman grupos, su centroide puede caer en un espacio ambiental vacío. Revísalo con elipsoides por grupo y con el hipervolumen antes de usar la distancia al centroide como óptimo.
- El ancho de banda de Silverman suaviza de más las nubes multimodales; usa `bandwidth_sensitivity` para probar si un hueco es robusto.

## Pruebas

```bash
pip install -e ".[dev]"
pytest -q   # solo datos sintéticos
```

## Repositorios relacionados

[visión](https://github.com/lutjanus/sigalt-vision-py), [distribución de especies](https://github.com/lutjanus/sigalt-sdm-py) · [R](https://github.com/lutjanus/sigalt-sdm-r), [hábitats](https://github.com/lutjanus/sigalt-habitats-py) · [R](https://github.com/lutjanus/sigalt-habitats-r), [mallas 3D](https://github.com/lutjanus/sigalt-mesh3d-py) · [R](https://github.com/lutjanus/sigalt-mesh3d-r), [estadística](https://github.com/lutjanus/sigalt-stats-py) · [R](https://github.com/lutjanus/sigalt-stats-r), [Monte Carlo económico](https://github.com/lutjanus/sigalt-econ-py) · [R](https://github.com/lutjanus/sigalt-econ-r)

## Cita y licencia

Licencia MIT. Cita este software como indica [CITATION.cff](CITATION.cff) (agrega el DOI de Zenodo después de la primera versión), junto con los métodos que usaste: Osorio-Olvera et al. (2020) for ntbox; Qiao et al. (2016) for NicheA; Blonder et al. (2014) for hypervolumes; Broennimann et al. (2012) for niche overlap tests.
