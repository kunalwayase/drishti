"""Tier 2 sensitivity at 230 and 345 GHz, and the M87* ring-model baseline test at both bands.
All assumptions are stated here and written to radio.json."""
import json
import numpy as np
from drishti import design as d, ring

BANDS = {
  # space 10 m dish: system temperature, aperture efficiency (incl. 25 um rms surface, Ruze);
  # phased-ALMA partner SEFD (order of magnitude); ground coherence time; long (phase-stabilised) integration
  "230 GHz": dict(lam=1.3e-3, tsys=100.0, eta=0.60, alma_sefd=90.0, tau_short=10.0, tau_long=300.0),
  "345 GHz": dict(lam=0.869e-3, tsys=150.0, eta=0.60 * np.exp(-(4*np.pi*25e-6/0.869e-3)**2) / np.exp(-(4*np.pi*25e-6/1.3e-3)**2),
                  alma_sefd=180.0, tau_short=5.0, tau_long=300.0),
}
BW = 16e9   # Hz, i.e. 64 Gbit/s at 2-bit Nyquist sampling
COMPONENTS = {"main": (0.5, 42, 10), "n1": (0.1, 39.6, 0.5), "n2": (0.005, 39.6, 0.02)}   # Jy, uas, uas (same at both bands: assumption)
B = np.logspace(6, 10, 6000)
out = {}
for name, p in BANDS.items():
    sefd = d.sefd(10, p["tsys"], p["eta"])
    # 7-sigma thresholds, rounded to whole mJy as quoted in the text
    s_short = round(7 * d.baseline_sigma(sefd, p["alma_sefd"], BW, p["tau_short"]) * 1e3) / 1e3
    s_long = round(7 * d.baseline_sigma(sefd, p["alma_sefd"], BW, p["tau_long"]) * 1e3) / 1e3
    res = {"eta": p["eta"], "tsys": p["tsys"], "sefd_space": sefd, "alma_sefd": p["alma_sefd"],
           "tau_short": p["tau_short"], "thr_short_mJy": s_short * 1e3, "thr_long_mJy": s_long * 1e3}
    for c, (f, D, w) in COMPONENTS.items():
        env = ring.ring_envelope(B, p["lam"], f, D, w)
        res[f"bmax_{c}_short_km"] = ring.longest_detectable(B, env, s_short) / 1e3
        res[f"bmax_{c}_long_km"] = ring.longest_detectable(B, env, s_long) / 1e3
    res["res_uas_300k"] = p["lam"] / 3e8 * 206265e6
    res["res_uas_at_n1_long"] = p["lam"] / (res["bmax_n1_long_km"] * 1e3) * 206265e6
    out[name] = res
    print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()})
json.dump(out, open("radio.json", "w"), indent=1)
