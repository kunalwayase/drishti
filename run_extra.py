"""Extra scenarios: 8 x 8 multi-epoch map at 10 pc (100 km limit, two formation scales)
and 3-hour Alpha Centauri snapshots. Writes extra.json."""
import json
import numpy as np
from drishti import design as d, uvsim

A = 6 * np.pi * 7.5 ** 2
R10 = d.photon_flux_vmag(d.earth_twin_vmag(10)) * A * 0.2
RAC = d.photon_flux_vmag(d.earth_twin_vmag(1.34)) * A * 0.2
out = {"map8_10pc_days": {}, "acen_3h": {}}
for days in (0.5, 1, 1.5, 2, 3, 10):
    cs = [float(uvsim.simulate(8, scales=(1.0, 0.6), n_angles=12, photons=R10 * days * 86400, seed=s)["corr"]) for s in (1, 2, 3)]
    out["map8_10pc_days"][days] = cs; print("8x8 map", days, "days", np.round(cs, 3), flush=True)
for n, sc in ((7, (1.0,)), (10, (1.0, 0.6)), (14, (1.0, 0.7, 0.45, 0.25))):
    cs = [float(uvsim.simulate(n, scales=sc, n_angles=12, photons=RAC * 3 * 3600, seed=s)["corr"]) for s in (1, 2, 3)]
    out["acen_3h"][f"N{n}_scales{len(sc)}"] = cs; print("Alpha Cen 3 h", n, np.round(cs, 3), flush=True)
json.dump(out, open("extra.json", "w"), indent=1)
