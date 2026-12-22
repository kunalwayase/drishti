"""Visibility of thin, Gaussian-profile rings, used to test the
brightness-temperature baseline estimate against a ring-like source."""
import numpy as np
from scipy.special import j0

UAS = np.pi / 180 / 3600 / 1e6


def ring_visibility(baseline_m, wavelength, flux_jy, diameter_uas, fwhm_uas):
    """Complex visibility (Jy) of a circular ring with Gaussian radial profile."""
    rho = np.asarray(baseline_m) / wavelength
    r = diameter_uas / 2 * UAS
    w = fwhm_uas * UAS
    return flux_jy * j0(2 * np.pi * r * rho) * np.exp(-(np.pi * w * rho) ** 2 / (4 * np.log(2)))


def ring_envelope(baseline_m, wavelength, flux_jy, diameter_uas, fwhm_uas):
    """Upper envelope of |V|: Bessel envelope times the width taper."""
    rho = np.asarray(baseline_m) / wavelength
    r = diameter_uas / 2 * UAS
    w = fwhm_uas * UAS
    x = 2 * np.pi * r * rho
    bessel_env = np.minimum(1.0, np.sqrt(2 / (np.pi * np.maximum(x, 1e-9))))
    return flux_jy * bessel_env * np.exp(-(np.pi * w * rho) ** 2 / (4 * np.log(2)))


def ring_brightness_temperature(wavelength, flux_jy, diameter_uas, fwhm_uas):
    """Mean brightness temperature of the ring (Rayleigh-Jeans)."""
    k = 1.380649e-23
    omega = np.pi * diameter_uas * UAS * fwhm_uas * UAS
    return flux_jy * 1e-26 * wavelength ** 2 / (2 * k * omega)


def longest_detectable(baselines_m, envelope_jy, threshold_jy):
    """Longest baseline at which the envelope is still above the threshold."""
    ok = np.where(envelope_jy >= threshold_jy)[0]
    return baselines_m[ok[-1]] if len(ok) else 0.0
