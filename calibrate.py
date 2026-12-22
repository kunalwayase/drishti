"""Calibrate the interferometric photon penalty kappa for the six-element model.

kappa(N, formation) = photons needed for a mean reconstruction fidelity r >= R_TARGET
                      / photons the ideal filled-aperture formula needs for S = 10, beta = 3.
With kappa defined this way, the photon budget N_ph and the simulations agree by construction
for the same set-up. Writes calibration.json.
"""
import json
import numpy as np
from drishti import uvsim

R_TARGET, S, BETA, SEEDS = 0.9, 10.0, 3.0, (1, 2, 3)
FORMATIONS = {"1 scale": (1.0,), "2 scales": (1.0, 0.6), "4 scales": (1.0, 0.7, 0.45, 0.25)}
NS = (6, 8, 10, 14)

def mean_r(n, sc, photons):
    return float(np.mean([uvsim.simulate(n, scales=sc, n_angles=12, photons=photons, seed=s)["corr"] for s in SEEDS]))

def ideal_photons(n):
    return np.pi / 4 * n ** 2 * S ** 2 * (1 + BETA)

out = {}
for fname, sc in FORMATIONS.items():
    for n in NS:
        r_nf = mean_r(n, sc, None)
        rec = {"r_noisefree": round(r_nf, 3)}
        if r_nf < R_TARGET:
            rec["kappa"] = None; rec["note"] = "uv-limited: target fidelity not reached even without noise"
        else:
            lo, hi = 2.0, 10.0                     # log10 photons
            if mean_r(n, sc, 10 ** hi) < R_TARGET:
                rec["kappa"] = None; rec["note"] = "not reached at 1e10 photons"
            else:
                for _ in range(8):
                    mid = (lo + hi) / 2
                    if mean_r(n, sc, 10 ** mid) >= R_TARGET: hi = mid
                    else: lo = mid
                rec["photons_needed"] = float(10 ** hi)
                rec["kappa"] = round(float(10 ** hi / ideal_photons(n)), 1)
        out.setdefault(fname, {})[str(n)] = rec
        print(fname, n, rec, flush=True)
json.dump(out, open("calibration.json", "w"), indent=1)
