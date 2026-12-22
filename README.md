# DRISHTI: resolution-budget design method and simulations

Code accompanying the study *Seeing Back in Time: DRISHTI, a Two-Tier Distributed Interferometric Observatory* by Kunal Wayase (December 2026).

It implements the resolution-budget design method,

    N_eff = min(N_B, N_ph, N_uv)

where N_B is the baseline (diffraction) budget, N_ph the photon budget within the time a target stays unchanged, and N_uv the uv-coverage budget. It also contains the simulations used to test it.

## Contents

| File | What it does |
|---|---|
| `drishti/design.py` | The three budgets, required baseline, area and configurations, radio sensitivity, brightness-temperature baseline estimate |
| `drishti/uvsim.py` | Toy planet map, non-redundant 6-element formation, uv coverage, photon-noise visibilities, regularised non-negative reconstruction |
| `drishti/ring.py` | Visibilities of thin Gaussian-profile rings (toy model of M87*) |
| `run_sims.py` | Runs the main scenarios; writes `results.npz`, `results.json`, `sweep.json` |
| `run_extra.py` | 8 x 8 map at 10 pc (100 km baseline limit) and 3-hour Alpha Centauri snapshots; writes `extra.json` |
| `calibrate.py` | Calibrates the photon penalty kappa (photons for mean r >= 0.9 / ideal photons) for several image sizes and formations; writes `calibration.json` |
| `robustness.py` | Recalibrates kappa for six planet maps and three beam-combiner noise models; writes `robustness.json` |
| `radio_bands.py` | Tier 2 sensitivity and the M87* ring test at 230 and 345 GHz, with all assumptions; writes `radio.json` |
| `make_numbers.py` | Single source of truth: computes every number quoted in the study into `numbers.json` |
| `make_figures.py` | Makes Figures 1 to 5 in `figures/` |

## Reproduce

```bash
pip install -r requirements.txt
python run_sims.py        # about 5 minutes on a laptop
python run_extra.py       # about 3 minutes
python calibrate.py       # about 15 minutes
python robustness.py      # about 25 minutes
python radio_bands.py
python make_numbers.py
python make_figures.py
```

## Quick example

```python
import numpy as np
from drishti import design as d

flux = d.photon_flux_vmag(d.earth_twin_vmag(10))      # Earth twin at 10 pc
area = 6 * np.pi * 7.5**2                              # six 15 m collectors
print(d.resolution_budget(d.R_EARTH_DIAM, 10 * d.PC, 500e-9, 1e5,
                          flux, area, 3 * 3600, n_tel=6, n_configs=72, kappa=100))
# -> limited by photons: about 1 resolution element in a 3-hour snapshot
```

## Main results

- The photon penalty kappa is not a constant. In this six-element model it is about 13 to 35 when the formation covers enough baseline lengths for the image size, and about 127 to 256 near the uv-coverage limit. These values are specific to this model.
- uv coverage: rotating a 6-element formation at one scale is not enough for a 30 x 30 map (r = 0.31 without noise); six scales give r = 0.99.
- Earth twin at 10 pc: a 100 km baseline limits images to about 8 x 8; a static 8 x 8 map reaches r = 0.90 after about 1.5 days of photons.
- Earth-sized planet at Alpha Centauri: 3-hour snapshots give r = 0.93 at 10 x 10 (two scales) and r = 0.92 at 14 x 14 (four scales, about 23 km baseline).
- M87* ring model: the first photon subring stays detectable to about 120,000 to 300,000 km at 230 GHz.

## Limitations

Toy (smooth) planet map, one approximate beam-combiner noise model, static maps, kappa from three noise realisations, illustrative black-hole model, no instrument or formation errors. The results show which effects dominate; they do not validate an observatory.

## Licence

MIT
