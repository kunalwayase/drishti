"""Make the figures used in the study from results.npz, sweep.json and the models."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from drishti import design as d, ring

S = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TXT,
    "xtick.color": TXT2, "ytick.color": TXT2, "axes.titlesize": 10, "axes.titlecolor": TXT,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "savefig.dpi": 200})

def save(fig, name):
    fig.savefig(f"figures/{name}.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

# 1. photon budget: snapshot resolution vs distance (six 15 m collectors, kappa from calibration)
cal = json.load(open("calibration.json"))
k_ok = [r["kappa"] for f in ("2 scales", "4 scales") for r in cal[f].values() if r.get("kappa") and r["kappa"] < 50]
k_hi = max(r["kappa"] for f in cal for r in cal[f].values() if r.get("kappa"))
dist = np.linspace(1.2, 15, 300)
F = d.photon_flux_vmag(d.earth_twin_vmag(dist)); A = 6 * np.pi * 7.5**2
cases = [("Ideal filled aperture (κ = 1)", 1), (f"Calibrated, adequate coverage (κ = {min(k_ok):.0f})", min(k_ok)),
         (f"Calibrated, adequate coverage (κ = {max(k_ok):.0f})", max(k_ok)), (f"Calibrated, near uv limit (κ = {k_hi:.0f})", k_hi)]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for (lab, k), c in zip(cases, S):
    ax.plot(dist, d.n_photon_limited(3 * 3600, F, A, kappa=k), color=c, lw=2, label=lab)
ax.axhline(10, color=TXT2, lw=1, ls=(0, (3, 3)))
ax.text(14.9, 10.8, "10 × 10 snapshot", ha="right", color=TXT2, fontsize=8)
ax.set_yscale("log"); ax.set_xlim(1, 15)
ax.set_xlabel("Distance of Earth twin (parsecs)")
ax.set_ylabel("Resolution elements across disc\nin a 3-hour snapshot")
ax.legend(loc="upper right", fontsize=8)
ax.set_title("Six 15 m collectors; κ values are specific to this study's six-element model", loc="left")
save(fig, "fig1_photon_budget")

# 2. photon sweeps at one and two formation scales
sw = json.load(open("sweep.json"))
fig, ax = plt.subplots(figsize=(6.4, 3.3))
for (lab, data), c in zip(sw.items(), S):
    fac = np.array([float(k) for k in data]); vals = np.array(list(data.values()))
    for i in range(vals.shape[1]):
        ax.scatter(fac, vals[:, i], s=20, color=c, alpha=0.35, edgecolor="white", lw=0.8, zorder=3)
    ax.plot(fac, vals.mean(1), color=c, lw=2, marker="o", ms=5, zorder=4, label=f"Formation rotated at {lab}")
ax.axhline(0.9, color=TXT2, lw=1, ls=(0, (3, 3))); ax.text(1.05, 0.92, "r = 0.9 (calibration target)", color=TXT2, fontsize=8)
ax.set_xscale("log"); ax.set_ylim(-0.05, 1.05)
ax.set_xlabel("Photons collected, as a multiple of a 3-hour exposure with 6 × 15 m (≈ 32,000)")
ax.set_ylabel("Correlation with true map")
ax.legend(loc="lower right", fontsize=8)
ax.set_title("10 × 10 image of an Earth twin at 10 pc (simulated, 3 noise realisations)", loc="left")
save(fig, "fig2_photon_sweep")

# 3. uv coverage
R = np.load("results.npz")
fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.2))
for ax, k, t in zip(axs, ["N30_rot_noisefree", "N30_multi_noisefree"],
                    ["Rotation only (360 visibilities)", "Rotation + 6 scales (2,160 visibilities)"]):
    uv = R[f"{k}__uv"]; uv = np.vstack([uv, -uv])
    ax.scatter(uv[:, 0], uv[:, 1], s=1.5, color=S[0], lw=0)
    ax.set_aspect("equal"); ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
    ax.set_title(t, fontsize=9, loc="left"); ax.set_xlabel("u / u_max"); ax.grid(False)
axs[0].set_ylabel("v / u_max")
save(fig, "fig3_uv_coverage")

# 4. reconstructions
J = json.load(open("results.json"))
rows = [[("N10_3h", "truth", "True map (10 elements)"), ("N10_3h", "rec", "3 h, 6 × 15 m"), ("N10_3h_x100", "rec", "100 × more photons"), ("N10_noisefree", "rec", "No noise")],
        [("N30_multi_noisefree", "truth", "True map (30 elements)"), ("N30_rot_noisefree", "rec", "No noise, rotation only"), ("N30_multi_12day", "rec", "12 days, 6 scales"), ("N30_multi_120day", "rec", "120 days, 6 scales")]]
fig, axs = plt.subplots(2, 4, figsize=(6.6, 3.7))
for r_, row in enumerate(rows):
    for c_, (k, f, t) in enumerate(row):
        ax = axs[r_, c_]; img = R[f"{k}__{f}"]; disc = R[f"{k}__disc"]
        m = np.where(disc, img, np.nan); lo, hi = np.nanmin(m), np.nanmax(m)
        if hi - lo < 1e-3 * max(abs(hi), 1e-12): lo, hi = lo - 1, hi + 1   # flat map -> mid grey
        ax.imshow(m, cmap="gray", vmin=lo, vmax=hi)
        lab = t if f == "truth" else f"{t}\nr = {J[k]['corr']:.2f}"
        ax.set_title(lab, fontsize=7.5); ax.axis("off")
save(fig, "fig4_reconstructions")

# 5. ring visibilities
lam = 1.3e-3; B = np.logspace(6.3, 9.5, 3000)
comps = [("Main emission ring (0.5 Jy, 10 μas wide)", 0.5, 42, 10),
         ("n = 1 photon subring (0.1 Jy, 0.5 μas)", 0.1, 39.6, 0.5),
         ("n = 2 photon subring (5 mJy, 0.02 μas)", 0.005, 39.6, 0.02)]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for (lab, f, D, w), c in zip(comps, S):
    ax.plot(B / 1e3, ring.ring_envelope(B, lam, f, D, w), color=c, lw=2, label=lab)
for thr, lab in ((0.009, "9 mJy (7σ, 10 s, space–ALMA)"), (0.002, "2 mJy (7σ, 300 s)")):
    ax.axhline(thr, color=TXT2, lw=1, ls=(0, (3, 3))); ax.text(2.9e6, thr * 1.12, lab, color=TXT2, fontsize=7.5, ha="right")
for x, lab in ((12742, "Earth diameter"), (384400, "Moon distance")):
    ax.axvline(x, color="#bbbbbb", lw=1); ax.text(x * 0.93, 1.3e-4, lab, color=TXT2, fontsize=7.5, rotation=90, va="bottom", ha="right")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-4, 1); ax.set_xlim(2e3, 3e6)
ax.set_xlabel("Baseline (km), 230 GHz"); ax.set_ylabel("Visibility envelope (Jy)")
ax.legend(loc="upper right", fontsize=7.5)
ax.set_title("Toy ring model of M87* (illustrative component fluxes and widths)", loc="left")
save(fig, "fig5_ring_visibility")
print("ok")
