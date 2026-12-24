"""Checks of pch_quad.py. Run with `python test_pch_quad.py` or pytest."""

import numpy as np

from pch_quad import (GAMMA, MAX_PHOTON, binned_chi2, bn_analysis, pch,
                      single_molecule_distribution)

EPS, N_R, BKG = 20.0, 1.5, 20.0      # arbitrary test values


def simulate(n_frames, half_width, seed=1):
    """Photon counts from molecules placed at random in a 3D box.

    Uses the PSF in real coordinates, without any change of variables.
    """
    rng = np.random.default_rng(seed)
    w0, wz = 0.25, 1.0
    half = np.array([half_width, half_width, 4 * half_width])
    v_eff = np.pi ** 1.5 * w0 ** 2 * wz
    m = rng.poisson(N_R / v_eff * np.prod(2 * half), n_frames)
    x, y, z = rng.uniform(-half, half, (m.sum(), 3)).T
    w = np.exp(-2 * (x ** 2 + y ** 2) / w0 ** 2 - 2 * z ** 2 / wz ** 2)
    frame = np.repeat(np.arange(n_frames), m)
    return rng.poisson(BKG + EPS / GAMMA * np.bincount(frame, w, n_frames))


def test_moments():
    """Mean and variance must return the eps and n_R that were put in."""
    k, p = pch(EPS, N_R, BKG, 1)
    mean = (k * p).sum()
    var = (k ** 2 * p).sum() - mean ** 2
    assert np.isclose(p.sum(), 1, atol=1e-9)
    assert np.isclose(mean, EPS * N_R + BKG, rtol=1e-4)
    assert np.isclose(var, mean + EPS ** 2 * N_R, rtol=1e-4)


def test_independent_of_reference_volume():
    ref = pch(EPS, N_R, BKG, 1)[1]
    for l_max in (20, 30):
        assert np.abs(pch(EPS, N_R, BKG, 1, l_max)[1] - ref).max() < 1e-5


def test_molecule_number_sum():
    """The sum over m equals the closed form exp(n0 (P(z) - 1)) of the generating function."""
    n0 = N_R * 12 ** 1.5 * 4 / 3 * np.pi / (2 * np.pi) ** 1.5
    size = 4 * MAX_PHOTON
    z = np.exp(-2j * np.pi * np.arange(size) / size)
    p1 = np.fft.fft(single_molecule_distribution(EPS), size)
    closed = np.fft.ifft(np.exp(n0 * (p1 - 1) + BKG * (z - 1))).real[:MAX_PHOTON]
    assert np.abs(pch(EPS, N_R, BKG, 1)[1] - closed).max() < 1e-12


def test_against_3d_simulation():
    """The whole histogram, not only its moments, matches a direct simulation."""
    for half_width in (0.6, 0.9):
        counts = simulate(100_000, half_width)
        chi2, _, observed, _ = binned_chi2(counts, EPS, N_R, BKG)
        dof = len(observed) - 1
        assert chi2 < dof + 4 * np.sqrt(2 * dof), (half_width, chi2, dof)
        r = bn_analysis(counts, BKG)
        assert np.isclose(r["eps"], EPS, rtol=0.03) and np.isclose(r["n_R"], N_R, rtol=0.03)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
