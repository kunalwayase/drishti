"""Robustness of the photon penalty kappa: recalibrate it for different planet maps
and beam-combiner noise models, with the same criterion as calibrate.py
(mean r >= 0.9 over three noise realisations). Writes robustness.json."""
import json, sys
import numpy as np
from drishti import uvsim

R_TARGET, S, BETA, SEEDS = 0.9, 10.0, 3.0, (1, 2, 3)
CONFIGS = {"10 x 10, 2 scales": (10, (1.0, 0.6)), "10 x 10, 4 scales": (10, (1.0, 0.7, 0.45, 0.25)), "8 x 8, 2 scales": (8, (1.0, 0.6))}
CASES = {
    "Earth-like (reference)":   dict(map_kind="earth", map_seed=3, noise_model="allinone"),
    "Earth-like, other map 1":  dict(map_kind="earth", map_seed=11, noise_model="allinone"),
    "Earth-like, other map 2":  dict(map_kind="earth", map_seed=23, noise_model="allinone"),
    "Cloudy":                   dict(map_kind="cloudy", map_seed=3, noise_model="allinone"),
    "Banded":                   dict(map_kind="banded", map_seed=3, noise_model="allinone"),
    "Small bright spots":       dict(map_kind="spotty", map_seed=3, noise_model="allinone"),
    "Pairwise combiner":        dict(map_kind="earth", map_seed=3, noise_model="pairwise"),
    "Lossy combiner":           dict(map_kind="earth", map_seed=3, noise_model="lossy"),
}

def mean_r(n, sc, photons, kw):
    return float(np.mean([uvsim.simulate(n, scales=sc, n_angles=12, photons=photons, seed=s, **kw)["corr"] for s in SEEDS]))

out = {}
for cname, kw in CASES.items():
    for gname, (n, sc) in CONFIGS.items():
        r_nf = mean_r(n, sc, None, kw)
        rec = {"r_noisefree": round(r_nf, 3)}
        if r_nf < R_TARGET:
            rec["kappa"] = None
        else:
            lo, hi = 2.0, 10.0
            if mean_r(n, sc, 10 ** hi, kw) < R_TARGET:
                rec["kappa"] = None
            else:
                for _ in range(8):
                    mid = (lo + hi) / 2
                    if mean_r(n, sc, 10 ** mid, kw) >= R_TARGET: hi = mid
                    else: lo = mid
                rec["kappa"] = round(float(10 ** hi / (np.pi / 4 * n ** 2 * S ** 2 * (1 + BETA))), 1)
        out.setdefault(cname, {})[gname] = rec
        print(cname, "|", gname, rec, flush=True)
json.dump(out, open("robustness.json", "w"), indent=1)
