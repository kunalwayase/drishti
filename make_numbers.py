"""Single source of truth: every number the study quotes from the design method or the
simulations is computed here and written to numbers.json. The document is rendered
from templates that contain {{KEY}} tokens, so text, tables and code cannot drift apart."""
import json
import numpy as np
from drishti import design as d

A = 6 * np.pi * 7.5 ** 2
E = d.R_EARTH_DIAM
F10 = d.photon_flux_vmag(d.earth_twin_vmag(10))
FAC = d.photon_flux_vmag(d.earth_twin_vmag(1.34))
R10, RAC = F10 * A * 0.2, FAC * A * 0.2
cal = json.load(open("calibration.json"))
sw = json.load(open("sweep.json"))
res = json.load(open("results.json"))
ex = json.load(open("extra.json"))
m = lambda v: float(np.mean(v))
f2 = lambda x: f"{x:.2f}"

def kap(form, n): return cal[form][str(n)]["kappa"]
def days_needed(form, n, rate): return cal[form][str(n)]["photons_needed"] / rate / 86400

kap_ok = [kap(f, n) for f in ("2 scales", "4 scales") for n in (6, 8, 10, 14) if kap(f, n) and kap(f, n) < 50]
kap_hi = [v for f in cal for n, r in cal[f].items() if (v := r.get("kappa")) and v >= 50]

# largest N reachable in 3 h at Alpha Centauri from the calibration (any formation)
ac_photons = RAC * 3 * 3600
ac_best = max(int(n) for f in cal for n, r in cal[f].items() if r.get("photons_needed") and r["photons_needed"] <= ac_photons)
# Earth twin at 10 pc, 3-hour snapshot, using the lowest calibrated kappa (optimistic)
n_snap_10 = float(d.n_photon_limited(3 * 3600, F10, A, kappa=min(kap_ok)))

N = {
 "NB_10PC_100KM": f"{d.n_from_baseline(1e5, E, 10*d.PC, 500e-9):.0f}",
 "B_N30_10PC_KM": f"{d.baseline_required(30, E, 10*d.PC, 500e-9)/1e3:.0f}",
 "B_AC_N10_KM": f"{d.baseline_required(10, E, 1.34*d.PC, 500e-9)/1e3:.0f}",
 "B_AC_N14_KM": f"{d.baseline_required(14, E, 1.34*d.PC, 500e-9)/1e3:.0f}",
 "AC_BRIGHT": f"{(10/1.34)**2:.0f}",
 "PH_10PC_3H": f"{round(R10*3*3600, -3):,.0f}",
 "NUV_48": f"{d.n_uv_limited(48, 6):.0f}",
 "PH_AC_3H_M": f"{ac_photons/1e6:.1f}",
 "NPH_10PC_3H_IDEAL": f"{d.n_photon_limited(3*3600, F10, A):.0f}",
 "NPH_10PC_3H_CAL": f"{n_snap_10:.0f}",
 "AC_BEST_N": str(ac_best),
 "KAPPA_OK_LO": f"{min(kap_ok):.0f}", "KAPPA_OK_HI": f"{max(kap_ok):.0f}",
 "KAPPA_HI_LO": f"{min(kap_hi):.0f}", "KAPPA_HI_HI": f"{max(kap_hi):.0f}",
 "KAPPA_1SC_N10": f"{kap('1 scale', 10):.0f}", "KAPPA_2SC_N10": f"{kap('2 scales', 10):.0f}",
 "MAP8_DAYS_CAL": f"{days_needed('2 scales', 8, R10):.1f}",
 "R_SW1_1": f2(m(sw['1 scale']['1'])), "R_SW1_100": f2(m(sw['1 scale']['100'])), "R_SW1_1000": f2(m(sw['1 scale']['1000'])),
 "R_SW2_1": f2(m(sw['2 scales']['1'])), "R_SW2_30": f2(m(sw['2 scales']['30'])), "R_SW2_100": f2(m(sw['2 scales']['100'])),
 "R_N30_ROT": f2(res['N30_rot_noisefree']['corr']), "R_N30_MULTI": f2(res['N30_multi_noisefree']['corr']),
 "R_N30_12D": f2(res['N30_multi_12day']['corr']), "R_N30_120D": f2(res['N30_multi_120day']['corr']),
 "R_AC7": f2(m(ex['acen_3h']['N7_scales1'])), "R_AC10": f2(m(ex['acen_3h']['N10_scales2'])), "R_AC14": f2(m(ex['acen_3h']['N14_scales4'])),
 "R_MAP8_1D": f2(m(ex['map8_10pc_days']['1'])), "R_MAP8_15D": f2(m(ex['map8_10pc_days']['1.5'])),
 "R_MAP8_3D": f2(m(ex['map8_10pc_days']['3'])), "R_MAP8_10D": f2(m(ex['map8_10pc_days']['10'])),
}
for f in cal:
    for n, r in cal[f].items():
        N[f"K_{f.split()[0]}SC_N{n}"] = f"{r['kappa']:.0f}" if r.get("kappa") else "uv-limited"

# Sensitivity to assumptions: scale our calibrated times to the more conservative
# visible-nuller assumptions of Turyshev (2025): 10 nm band, total efficiency
# 0.10 x 0.50 x 0.8 x 0.7, residual stellar leakage 1e-7 of the star.
OURS = dict(band=1000.0, eta=0.2, beta=3.0)
TUR = dict(band=100.0, eta=0.10 * 0.50 * 0.8 * 0.7, beta=1e-7 / 1.2e-10)
f_band = OURS["band"] / TUR["band"]
f_eta = OURS["eta"] / TUR["eta"]
f_beta = (1 + TUR["beta"]) / (1 + OURS["beta"])
f_all = f_band * f_eta * f_beta
t_ac10 = cal["2 scales"]["10"]["photons_needed"] / RAC          # seconds, our assumptions
t_map8 = cal["2 scales"]["8"]["photons_needed"] / R10
def human(sec):
    h = sec / 3600
    if h < 48: return f"{h:.1f} hours"
    d = h / 24
    if d < 365: return f"{d:.0f} days"
    return f"{d/365.25:.1f} years" if d < 3650 else f"{d/365.25:.0f} years"
N.update({
 "SENS_TUR_ETA": f"{TUR['eta']:.3f}", "SENS_TUR_BETA": f"{TUR['beta']:.0f}",
 "SENS_F_BAND": f"{f_band:.0f}", "SENS_F_ETA": f"{f_eta:.0f}", "SENS_F_BETA": f"{f_beta:.0f}", "SENS_F_ALL": f"{round(f_all, -3):,.0f}",
 "SENS_AC_OURS": human(t_ac10), "SENS_AC_BAND": human(t_ac10 * f_band), "SENS_AC_ETA": human(t_ac10 * f_eta),
 "SENS_AC_BETA": human(t_ac10 * f_beta), "SENS_AC_ALL": human(t_ac10 * f_all),
 "SENS_M8_OURS": human(t_map8), "SENS_M8_BAND": human(t_map8 * f_band), "SENS_M8_ETA": human(t_map8 * f_eta),
 "SENS_M8_BETA": human(t_map8 * f_beta), "SENS_M8_ALL": human(t_map8 * f_all),
})

# Robustness of kappa (robustness.py) and Tier 2 bands (radio_bands.py)
rob = json.load(open("robustness.json"))
radio = json.load(open("radio.json"))
CFG = {"10 x 10, 2 scales": "N10S2", "10 x 10, 4 scales": "N10S4", "8 x 8, 2 scales": "N8S2"}
CASEKEY = {c: f"C{i}" for i, c in enumerate(rob)}
for c, row in rob.items():
    for g, rec in row.items():
        N[f"ROB_{CASEKEY[c]}_{CFG[g]}"] = f"{rec['kappa']:.0f}" if rec.get("kappa") else "not reached"
NB = [c for c in rob if c != "Banded"]          # Earth-like class: all maps and combiners except the low-contrast banded map
for g, tag in CFG.items():
    ks = [rob[c][g]["kappa"] for c in NB if rob[c][g].get("kappa")]
    N[f"ROB_{tag}_LO"] = f"{min(ks):.0f}"; N[f"ROB_{tag}_HI"] = f"{max(ks):.0f}"
allk = [rob[c][g]["kappa"] for c in NB for g in CFG if rob[c][g].get("kappa")]
bandk = [rob["Banded"][g]["kappa"] for g in CFG]
N["ROB_EL_LO"] = f"{min(allk):.0f}"; N["ROB_EL_HI"] = f"{max(allk):.0f}"
N["ROB_BAND_LO"] = f"{min(bandk):.0f}"; N["ROB_BAND_HI"] = f"{max(bandk):.0f}"
N["ROB_REF_N10S2"] = f"{rob['Earth-like (reference)']['10 x 10, 2 scales']['kappa']:.0f}"
ideal = lambda n: np.pi / 4 * n ** 2 * 100 * 4
k = lambda c, g: rob[c][g]["kappa"]
worst_nb = lambda g: max(k(c, g) for c in NB)
hrs = lambda kap, n, rate: kap * ideal(n) / rate / 3600
N["ROB_AC_N_WORST"] = f"{d.n_photon_limited(3 * 3600, FAC, A, kappa=max(allk)):.0f}"
N["ROB_AC10_REF_H"] = f"{hrs(k('Earth-like (reference)', '10 x 10, 2 scales'), 10, RAC):.1f}"
N["ROB_AC10_WORST_H"] = f"{hrs(worst_nb('10 x 10, 2 scales'), 10, RAC):.1f}"
N["ROB_AC10_BAND_H"] = f"{hrs(k('Banded', '10 x 10, 2 scales'), 10, RAC):.0f}"
N["ROB_M8_REF_D"] = f"{hrs(k('Earth-like (reference)', '8 x 8, 2 scales'), 8, R10)/24:.1f}"
N["ROB_M8_WORST_D"] = f"{hrs(worst_nb('8 x 8, 2 scales'), 8, R10)/24:.1f}"
N["ROB_M8_BAND_D"] = f"{hrs(k('Banded', '8 x 8, 2 scales'), 8, R10)/24:.0f}"
for b, tag in (("230 GHz", "R230"), ("345 GHz", "R345")):
    r = radio[b]
    N[f"{tag}_TSYS"] = f"{r['tsys']:.0f}"; N[f"{tag}_ETA"] = f"{r['eta']:.2f}"
    N[f"{tag}_SEFD"] = f"{round(r['sefd_space'], -2):,.0f}"; N[f"{tag}_ALMA"] = f"{r['alma_sefd']:.0f}"
    N[f"{tag}_TAU"] = f"{r['tau_short']:.0f}"
    N[f"{tag}_THS"] = f"{r['thr_short_mJy']:.0f}"; N[f"{tag}_THL"] = f"{r['thr_long_mJy']:.0f}"
    for c in ("main", "n1", "n2"):
        for t in ("short", "long"):
            v = r[f"bmax_{c}_{t}_km"]
            N[f"{tag}_{c.upper()}_{t.upper()}"] = "Not detected" if v == 0 else f"{round(v, -3):,.0f} km"
    N[f"{tag}_RES_N1L"] = f"{r['res_uas_at_n1_long']:.1f}"
json.dump(N, open("numbers.json", "w"), indent=1)
for k, v in N.items(): print(k, v)
