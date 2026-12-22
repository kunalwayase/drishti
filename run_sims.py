"""Run all scenarios used in the study and save results to results.npz/json."""
import json, time, sys
import numpy as np
from drishti import design as d, uvsim

F = d.photon_flux_vmag(d.earth_twin_vmag(10))
A = 6 * np.pi * 7.5 ** 2
R = F * A * 0.2                       # detected planet photons per second
HOUR = 3600
MULTI = (1.0, 0.75, 0.55, 0.4, 0.28, 0.18)
scen = {
  "N10_3h":            dict(n_res=10, scales=(1.0,), n_angles=12, photons=R*3*HOUR),
  "N10_3h_x100":       dict(n_res=10, scales=(1.0,), n_angles=12, photons=R*3*HOUR*100),
  "N10_noisefree":     dict(n_res=10, scales=(1.0,), n_angles=12, photons=None),
  "N30_rot_noisefree": dict(n_res=30, scales=(1.0,), n_angles=24, photons=None),
  "N30_multi_noisefree":dict(n_res=30, scales=MULTI, n_angles=24, photons=None),
  "N30_multi_12day":   dict(n_res=30, scales=MULTI, n_angles=24, photons=R*12*24*HOUR),
  "N30_multi_120day":  dict(n_res=30, scales=MULTI, n_angles=24, photons=R*120*24*HOUR),
}
only = sys.argv[1:] or list(scen)
out, summary = {}, {}
for k in only:
    t = time.time(); r = uvsim.simulate(**scen[k])
    summary[k] = {"corr": round(float(r["corr"]), 3), "n_vis": r["n_vis"], "lambda": float(r["lambda"]),
                  "chi2": round(float(r["chi2"]), 2), "seconds": round(time.time() - t, 1)}
    print(k, summary[k], flush=True)
    for f in ("truth", "rec", "uv", "disc"): out[f"{k}__{f}"] = r[f]
np.savez_compressed("results.npz", **out)
json.dump(summary, open("results.json", "w"), indent=1)

# photon sweeps for the 10 x 10 snapshot at one and two formation scales (3 noise realisations each)
if not sys.argv[1:]:
    sweep = {}
    for label, sc in (("1 scale", (1.0,)), ("2 scales", (1.0, 0.6))):
        sweep[label] = {}
        for fac in (1, 3, 10, 30, 100, 300, 1000):
            cs = [float(uvsim.simulate(10, scales=sc, n_angles=12, photons=R*3*HOUR*fac, seed=s)["corr"]) for s in (1, 2, 3)]
            sweep[label][fac] = cs; print("sweep", label, fac, np.round(cs, 3), flush=True)
    json.dump(sweep, open("sweep.json", "w"), indent=1)
