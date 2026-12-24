"""
Single-species photon counting histogram (PCH) from a number-and-brightness
(B&N) analysis, with the PSF average done by numerical integration.

Model
-----
With one molecule at a uniformly distributed position r in the reference volume
V0, the photon count follows (Chen, Mueller, So & Gratton, Biophys J 77:553, 1999)

    p(k; 1) = (1/V0) * Integral_V0 Poisson(k; eps0 * W(r)) d^3r,

    W(r) = exp(-2 (x^2 + y^2) / w0^2 - 2 z^2 / wz^2).

Scaling the axes by sqrt(2)/w0 and sqrt(2)/wz makes the PSF isotropic,
W = exp(-rho^2), and keeps a uniform distribution uniform, so d^3r becomes
4 pi rho^2 d(rho). Taking V0 as the region W > exp(-L_MAX), i.e.
rho < R = sqrt(L_MAX),

    p(k; 1) = (3 / R^3) * Integral_0^R rho^2 Poisson(k; eps0 exp(-rho^2)) d(rho).

The rho^2 weight is the statement that the solution is homogeneous. It is not a
modelling choice: without it the dim outer region is under-represented and a
false valley appears between the background peak and the bright shoulder.

The shape factor is not adjustable either. For this PSF

    gamma = Integral W^2 / Integral W = 2^(-3/2) = 0.3536,

and eps0 = eps / gamma converts the B&N brightness to the peak brightness.

Validity: see "Assumptions" in README.md.
"""

import warnings

import numpy as np
import pandas as pd
from scipy.integrate import quad_vec
from scipy.stats import poisson

GAMMA = 2.0 ** -1.5     # shape factor of a 3D Gaussian PSF
L_MAX = 12.0            # V0 is the region W > exp(-L_MAX)
MAX_PHOTON = 900        # photon counts 0 ... MAX_PHOTON - 1 are computed
_K = np.arange(MAX_PHOTON)


def bn_analysis(counts, bkg):
    """Apparent brightness eps and number n_R from a photon count time series.

    eps = (var - mean) / (mean - bkg)
    n_R = (mean - bkg) / eps

    counts : photons per time bin.
    bkg    : mean Poisson background per bin (dark counts + fast free dye).

    The whole mean is subtracted from the variance, background included,
    because background photons carry shot noise too.
    """
    counts = np.asarray(counts, dtype=float)
    mean, var = counts.mean(), counts.var(ddof=1)
    if not var > mean > bkg:
        raise ValueError(f"B&N needs var > mean > bkg, got {var:.4g}, {mean:.4g}, {bkg:.4g}")
    eps = (var - mean) / (mean - bkg)
    return dict(mean=mean, var=var, eps=eps, n_R=(mean - bkg) / eps)


def bootstrap_bn(counts, bkg, n_boot=4000, seed=0):
    """95% bootstrap confidence intervals of eps and n_R.

    Time bins are resampled independently, so the intervals are too narrow if
    neighbouring bins are correlated.
    """
    rng = np.random.default_rng(seed)
    counts = np.asarray(counts, dtype=float)
    boot = np.empty((n_boot, 2))
    for i in range(n_boot):
        s = rng.choice(counts, len(counts))
        mean, var = s.mean(), s.var(ddof=1)
        eps = (var - mean) / (mean - bkg)
        boot[i] = eps, (mean - bkg) / eps
    ci = np.percentile(boot, [2.5, 97.5], axis=0)
    return dict(eps_ci=tuple(ci[:, 0]), nR_ci=tuple(ci[:, 1]))


def single_molecule_distribution(eps, l_max=L_MAX):
    """p(k; 1): photon count distribution for exactly one molecule in V0.

    eps is the apparent (B&N) brightness.
    """
    def integrand(rho):
        return rho ** 2 * poisson.pmf(_K, eps / GAMMA * np.exp(-rho ** 2))

    integral, _ = quad_vec(integrand, 0.0, np.sqrt(l_max),
                           epsabs=1e-12, epsrel=0.0, norm="max")
    return 3.0 / l_max ** 1.5 * integral


def species_distribution(eps, n_R, l_max=L_MAX):
    """Photon count distribution of the diffusing species, without background.

    The number of molecules in V0 is Poisson distributed, and m molecules give
    the m-fold convolution of p(k; 1).
    """
    # n_R refers to V_eff = (Int W)^2 / Int W^2, which is (2 pi)^(3/2) in scaled
    # units; V0 is a sphere of radius sqrt(l_max) in the same units.
    n0 = n_R * (4.0 / 3.0 * np.pi * l_max ** 1.5) / (2.0 * np.pi) ** 1.5
    single = single_molecule_distribution(eps, l_max)
    total = np.zeros(MAX_PHOTON)
    current = np.zeros(MAX_PHOTON)
    current[0] = 1.0                                # m = 0: no photons
    m_max = int(n0 + 10.0 * np.sqrt(n0) + 30)
    for p_m in poisson.pmf(np.arange(m_max), n0):
        total += p_m * current
        current = np.convolve(current, single)[:MAX_PHOTON]
    return total


def pch(eps, n_R, bkg, n_frames, l_max=L_MAX):
    """Theoretical PCH as (photon counts, expected number of time bins).

    n_frames is the number of time bins in the measurement.
    """
    background = poisson.pmf(_K, bkg)
    prob = np.convolve(species_distribution(eps, n_R, l_max), background)[:MAX_PHOTON]
    missing = 1.0 - prob.sum()
    if missing > 1e-6:
        warnings.warn(f"probability {missing:.2g} lies at or above {MAX_PHOTON} photons; "
                      "raise MAX_PHOTON")
    return _K, prob * n_frames


def binned_chi2(counts, eps, n_R, bkg, bin_width=10, min_expected=5.0):
    """Pearson chi^2 between measured counts and the model.

    Bins of bin_width photons are merged until the model expects at least
    min_expected time bins in each. Bins with no observations count as well, and
    the last bin is open-ended, so no data or model probability is left out.

    Returns (chi2, bin edges, observed, expected).
    """
    counts = np.asarray(counts)
    _, freq = pch(eps, n_R, bkg, len(counts))
    edges, expected, acc = [0], [], 0.0
    for start in range(0, MAX_PHOTON, bin_width):
        acc += freq[start:start + bin_width].sum()
        if acc >= min_expected:
            edges.append(start + bin_width)
            expected.append(acc)
            acc = 0.0
    edges[-1] = np.inf
    expected[-1] += len(counts) - sum(expected)
    observed = np.histogram(counts, bins=edges)[0]
    expected = np.array(expected)
    return ((observed - expected) ** 2 / expected).sum(), edges, observed, expected


if __name__ == "__main__":
    CSV = "essential_data.csv"      # first column: time; then one column per condition
    N_FRAMES = 10000                # time bins to use per condition

    # Example values: replace them with your own column names and backgrounds.
    CONDITIONS = {                  # label: (column, mean background per bin)
        "sample_A": ("sample_A", 20.0),
        "sample_B": ("sample_B", 10.0),
    }

    raw = pd.read_csv(CSV, nrows=N_FRAMES + 1)
    for label, (column, bkg) in CONDITIONS.items():
        x = pd.to_numeric(raw[column], errors="coerce").dropna().to_numpy()[:N_FRAMES]
        r = bn_analysis(x, bkg)
        ci = bootstrap_bn(x, bkg)
        chi2, _, observed, _ = binned_chi2(x, r["eps"], r["n_R"], bkg)
        print(f"{label:>10}: eps = {r['eps']:6.1f} [{ci['eps_ci'][0]:.1f}, {ci['eps_ci'][1]:.1f}]  "
              f"n_R = {r['n_R']:6.3f} [{ci['nR_ci'][0]:.3f}, {ci['nR_ci'][1]:.3f}]  "
              f"chi2 = {chi2:.0f} ({len(observed)} bins, {len(x)} time bins)")
        k, freq = pch(r["eps"], r["n_R"], bkg, len(x))
        pd.DataFrame({"Photon_Count": k, "Model_Frequency": freq}).to_csv(
            f"pch_{label}.csv", index=False)
