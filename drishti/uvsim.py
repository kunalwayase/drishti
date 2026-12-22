"""uv coverage and image-reconstruction simulation for a free-flying array.

The simulation is deliberately simple: a static planet map on a pixel grid,
a 2-D formation that rotates and changes scale, photon-noise-limited
visibilities, and a regularised, non-negative least-squares reconstruction.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize


def planet_map(n_res, oversample=2, seed=3, pad=4, kind="earth"):
    """Toy albedo maps on a disc spanning n_res*oversample pixels. Returns (image, disc).
    kind = "earth"  : oceans (0.06), continents (0.30), polar caps (0.70)   [default]
           "cloudy" : the Earth-like map with bright, smaller-scale cloud patches (0.80)
           "banded" : latitudinal bands, as on a banded or icy planet
           "spotty" : dark disc with five small bright spots about one element across
    """
    rng = np.random.default_rng(seed)
    npx = int(n_res * oversample + 2 * pad)
    y, x = np.mgrid[:npx, :npx] - (npx - 1) / 2
    rad = n_res * oversample / 2
    r = np.hypot(x, y) / rad
    disc = r <= 1.0
    lat = np.abs(y) / rad
    if kind in ("earth", "cloudy"):
        noise = gaussian_filter(rng.standard_normal((npx, npx)), sigma=npx / 10)
        land = noise > np.quantile(noise[disc], 0.65)
        img = np.where(land, 0.30, 0.06)
        img = np.where(lat > 0.82, 0.70, img)
        if kind == "cloudy":
            cl = gaussian_filter(rng.standard_normal((npx, npx)), sigma=npx / 18)
            img = np.where(cl > np.quantile(cl[disc], 0.75), 0.80, img)
    elif kind == "banded":
        img = 0.30 + 0.20 * np.sin(2 * np.pi * 3 * (y / rad)) + 0.03 * gaussian_filter(rng.standard_normal((npx, npx)), 1.5)
        img = np.clip(img, 0.02, None)
    elif kind == "spotty":
        img = np.full((npx, npx), 0.06)
        for _ in range(5):
            while True:
                cx, cy = rng.uniform(-0.75, 0.75, 2) * rad
                if np.hypot(cx, cy) < 0.75 * rad: break
            img = np.where(np.hypot(x - cx, y - cy) <= oversample * 0.6, 0.50, img)
    else:
        raise ValueError(kind)
    img = np.where(disc, img, 0.0)
    return img / img.sum(), disc


def nonredundant_layout(n_tel, seed=7, trials=4000):
    """Random search for a compact 2-D layout with well-separated baselines."""
    rng = np.random.default_rng(seed)
    best, best_score = None, -1
    for _ in range(trials):
        p = rng.uniform(-1, 1, (n_tel, 2))
        p = p[np.hypot(*p.T) <= 1]
        if len(p) < n_tel:
            continue
        b = np.array([p[i] - p[j] for i in range(n_tel) for j in range(i + 1, n_tel)])
        bb = np.vstack([b, -b])
        d = np.hypot(*(bb[:, None, :] - bb[None, :, :]).transpose(2, 0, 1))
        np.fill_diagonal(d, 9)
        score = d.min()
        if score > best_score:
            best, best_score = p, score
    b = np.array([best[i] - best[j] for i in range(n_tel) for j in range(i + 1, n_tel)])
    return best / np.hypot(*b.T).max()          # longest baseline = 1


def uv_points(layout, scales, n_angles):
    """uv points (in units of the longest baseline) for a formation that is
    rotated through 180 degrees at each of several scale factors."""
    n = len(layout)
    base = np.array([layout[i] - layout[j] for i in range(n) for j in range(i + 1, n)])
    pts = []
    for s in scales:
        for a in np.linspace(0, np.pi, n_angles, endpoint=False):
            c, si = np.cos(a), np.sin(a)
            rot = base @ np.array([[c, -si], [si, c]]).T
            pts.append(s * rot)
    return np.vstack(pts)


def dft_matrix(uv_cycles_per_pixel, npx):
    y, x = np.mgrid[:npx, :npx] - (npx - 1) / 2
    phase = -2j * np.pi * (np.outer(uv_cycles_per_pixel[:, 0], x.ravel())
                           + np.outer(uv_cycles_per_pixel[:, 1], y.ravel()))
    return np.exp(phase)


def noise_sigma(model, n_tel, per_sample, beta):
    """Visibility noise relative to the total planet flux.
    "allinone": all beams combined together, sigma = K sqrt(1+beta) / sqrt(N_s)      [default]
    "pairwise": each pair combined separately, sigma = sqrt(K(K-1)) sqrt(1+beta) / sqrt(N_s)
    "lossy"   : all-in-one with combiner efficiency 0.8 and fringe visibility^2 0.7"""
    if model == "allinone":
        return n_tel * np.sqrt(1 + beta) / np.sqrt(per_sample)
    if model == "pairwise":
        return np.sqrt(n_tel * (n_tel - 1)) * np.sqrt(1 + beta) / np.sqrt(per_sample)
    if model == "lossy":
        return n_tel * np.sqrt(1 + beta) / np.sqrt(per_sample * 0.8 * 0.7)
    raise ValueError(model)


def simulate(n_res, n_tel=6, scales=(1.0,), n_angles=24, photons=None, beta=3.0,
             oversample=2, seed=1, map_kind="earth", map_seed=3, noise_model="allinone"):
    """Run one scenario. `photons` = detected planet photons over the whole
    observation (None = noise-free). Returns a dict with truth, reconstruction,
    uv points and the Pearson correlation inside the disc."""
    rng = np.random.default_rng(seed)
    truth, disc = planet_map(n_res, oversample, seed=map_seed, kind=map_kind)
    npx = truth.shape[0]
    layout = nonredundant_layout(n_tel)
    uv = uv_points(layout, scales, n_angles)
    # longest baseline resolves one element; pixel = element / oversample
    uv_pix = uv / oversample
    A = dft_matrix(uv_pix, npx)
    vis = A @ truth.ravel()
    if photons is None:
        sigma = np.full(len(vis), 1e-4)
    else:
        per_sample = photons / len(vis) * (n_tel * (n_tel - 1) / 2)
        sigma = np.full(len(vis), noise_sigma(noise_model, n_tel, per_sample, beta))
    vis_obs = vis + sigma / np.sqrt(2) * (rng.standard_normal(len(vis)) + 1j * rng.standard_normal(len(vis)))
    idx = np.where(disc.ravel())[0]
    Ad = A[:, idx]
    Ar, Ai = Ad.real, Ad.imag
    w = 1 / sigma ** 2

    def solve(lam):
        def f(xd):
            r = Ad @ xd - vis_obs
            img = np.zeros(npx * npx); img[idx] = xd; img = img.reshape(npx, npx)
            gx = np.diff(img, axis=1); gy = np.diff(img, axis=0)
            chi = np.sum(w * np.abs(r) ** 2)
            reg = lam * (np.sum(gx ** 2) + np.sum(gy ** 2))
            gr = 2 * (Ar.T @ (w * r.real) + Ai.T @ (w * r.imag))
            g = np.zeros((npx, npx))
            g[:, 1:] += 2 * lam * gx; g[:, :-1] -= 2 * lam * gx
            g[1:, :] += 2 * lam * gy; g[:-1, :] -= 2 * lam * gy
            return chi + reg, gr + g.ravel()[idx]
        x0 = np.full(len(idx), 1 / len(idx))
        res = minimize(f, x0, jac=True, method="L-BFGS-B",
                       bounds=[(0, None)] * len(idx), options={"maxiter": 400})
        r = Ad @ res.x - vis_obs
        # reduced chi^2: each complex visibility carries noise variance sigma^2 in total,
        # so E[w |r|^2] = 1 per visibility when the fit is at the noise level
        return res.x, np.sum(w * np.abs(r) ** 2) / len(vis)

    # Discrepancy principle: the strongest regularisation whose reduced chi^2 is
    # still <= 1 (fit at the noise level). Decade grid wide enough that the rule,
    # not the grid edge, decides; then one half-decade refinement step.
    best = None
    for lam in np.logspace(0, 13, 14):
        xd, chi2 = solve(lam)
        if best is None or chi2 <= 1.0:
            best = (lam, xd, chi2)
        if chi2 > 1.0:
            break
    lam_try = best[0] * np.sqrt(10)
    xd_t, chi2_t = solve(lam_try)
    if chi2_t <= 1.0:
        best = (lam_try, xd_t, chi2_t)
    lam, xd, chi2 = best
    rec = np.zeros(npx * npx); rec[idx] = xd; rec = rec.reshape(npx, npx)
    corr = np.corrcoef(truth[disc], rec[disc])[0, 1]
    return {"truth": truth, "rec": rec, "disc": disc, "uv": uv, "corr": corr,
            "n_vis": len(vis), "lambda": lam, "chi2": chi2}
