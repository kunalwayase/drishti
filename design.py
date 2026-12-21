"""Resolution-budget design method.

The effective number of resolution elements across a target is limited by three
independent budgets:

    N_eff = min(N_B, N_ph, N_uv)

N_B  : diffraction (baseline) budget      N_B  = B D / (lambda d)
N_ph : photon budget within the time the target stays unchanged
N_uv : uv-coverage budget from the number of telescopes and configurations

All functions use SI units unless the name says otherwise.
"""
import numpy as np

PC = 3.0857e16          # metre
AU = 1.496e11
K_B = 1.380649e-23
JY = 1e-26
R_EARTH_DIAM = 1.2742e7


def baseline_required(n_res, diameter, distance, wavelength):
    """Longest baseline needed for n_res resolution elements across a target."""
    return wavelength * n_res * distance / diameter


def n_from_baseline(baseline, diameter, distance, wavelength):
    """Diffraction budget N_B for a given longest baseline."""
    return baseline * diameter / (wavelength * distance)


def photon_flux_vmag(vmag, band_angstrom=1000.0):
    """Photon flux (photons s^-1 m^-2) for a V magnitude, using
    ~1000 photons s^-1 cm^-2 A^-1 at V = 0."""
    return 1000.0 * 10 ** (-0.4 * vmag) * band_angstrom * 1e4


def earth_twin_vmag(distance_pc, contrast=1.2e-10, sun_abs_v=4.83):
    """V magnitude of an Earth twin in reflected light near quadrature."""
    star_v = sun_abs_v + 5 * np.log10(np.asarray(distance_pc) / 10.0)
    return star_v - 2.5 * np.log10(contrast)


def exposure_time(n_res, flux, area, eta=0.2, snr=10.0, beta=3.0, kappa=1.0):
    """Time to reach `snr` per pixel over a disc of n_res elements across.
    kappa >= 1 is the extra photon cost of interferometric imaging (1 = ideal)."""
    n_pix = np.pi / 4 * np.asarray(n_res) ** 2
    return n_pix * snr ** 2 * (1 + beta) * kappa / (flux * area * eta)


def n_photon_limited(t_max, flux, area, eta=0.2, snr=10.0, beta=3.0, kappa=1.0):
    """Photon budget N_ph: largest disc (elements across) reachable within t_max."""
    return np.sqrt(4 * flux * area * eta * t_max / (np.pi * snr ** 2 * (1 + beta) * kappa))


def configurations_needed(n_res, n_tel, samples_per_config=1):
    """uv budget: configurations needed so that independent complex visibilities
    (each worth two real numbers) at least match the number of image pixels."""
    n_pix = np.pi / 4 * np.asarray(n_res) ** 2
    n_base = n_tel * (n_tel - 1) / 2
    return np.ceil(n_pix / (2 * n_base * samples_per_config))


def n_uv_limited(n_configs, n_tel, samples_per_config=1):
    """uv budget N_uv for a given number of independent configurations."""
    n_base = n_tel * (n_tel - 1) / 2
    return np.sqrt(4 * 2 * n_base * n_configs * samples_per_config / np.pi)


def b_max_brightness_temperature(t_b, s_min_jy):
    """Order-of-magnitude longest useful baseline for a source of brightness
    temperature t_b, given a detection threshold in Jy."""
    return np.sqrt(2 * K_B * t_b / (s_min_jy * JY))


def sefd(diameter, t_sys, eta_a):
    """System equivalent flux density in Jy."""
    area = np.pi * (diameter / 2) ** 2
    return 2 * K_B * t_sys / (eta_a * area) / JY


def baseline_sigma(sefd1, sefd2, bandwidth, tau):
    """Thermal noise (Jy) on one baseline."""
    return np.sqrt(sefd1 * sefd2) / np.sqrt(2 * bandwidth * tau)


def resolution_budget(diameter, distance, wavelength, baseline, flux, area, t_max,
                      n_tel, n_configs, eta=0.2, snr=10.0, beta=3.0, kappa=1.0):
    """Return the three budgets and the effective resolution N_eff."""
    nb = n_from_baseline(baseline, diameter, distance, wavelength)
    nph = n_photon_limited(t_max, flux, area, eta, snr, beta, kappa)
    nuv = n_uv_limited(n_configs, n_tel)
    budgets = {"N_B": float(nb), "N_ph": float(nph), "N_uv": float(nuv)}
    budgets["N_eff"] = min(budgets.values())
    budgets["limited_by"] = min(("N_B", "N_ph", "N_uv"), key=lambda k: budgets[k])
    return budgets
