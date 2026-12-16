"""Core processing: phasing, autophase on NumPy 2, baseline correction, signal regions."""

import numpy as np
import pytest

from desperate import processing as P


def test_first_order_phase_of_180_per_point_flips_every_other_point():
    n = 4096
    rng = np.random.default_rng(1)
    row = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    flipped = row * (-1.0) ** np.arange(n)
    # the 1D branch used 3.14159 for pi; both branches must now agree exactly
    assert np.allclose(P.phase(flipped, [0, 180 * n, 0, 0]), row)
    two_d = P.phase(flipped[:, None] * np.ones((1, 3)), [0, 180 * n, 0, 0], ax=0)[:, 0]
    assert np.allclose(two_d, row)


def test_autophase_runs_on_numpy_2():
    t = np.arange(2048)
    fid = np.exp(1j * (2 * np.pi * 0.05 * t + 0.7)) * np.exp(-t / 300)
    spec = np.fft.fftshift(np.fft.fft(fid))
    phases = P.autophase(spec, 2)
    assert len(phases) == 4


def test_fmc_returns_a_magnitude_spectrum():
    fid = np.exp(1j * 0.3 * np.arange(500))
    spec = P.fmc(fid, 1000.0)
    assert spec.size == P.autozero(fid) and np.all(spec >= 0)


def test_baseline_poly_recovers_a_known_baseline():
    n = 4096
    x = np.linspace(-1, 1, n)
    base = 0.08 + 0.05 * x - 0.12 * x**2 + 0.07 * x**3
    peaks = sum(a / (1 + ((x - c) / 0.004) ** 2) for a, c in [(1.0, -0.4), (0.6, 0.3)])
    signal = (np.abs(x + 0.4) < 0.1) | (np.abs(x - 0.3) < 0.1)
    corrected, fitted = P.baseline_poly(peaks + base, 3, signal=signal)
    # outside the masked regions the Lorentzian tails are ~1e-3; the fit absorbs a little of them
    assert np.max(np.abs(fitted - base)) < 2e-3
    assert np.allclose(corrected, peaks + base - fitted)
    # index list and 0/1 mask give the same answer; complex data too
    _, from_index = P.baseline_poly(peaks + base, 3, signal=np.flatnonzero(signal))
    assert np.allclose(fitted, from_index)
    _, complex_fit = P.baseline_poly((peaks + base) * np.exp(0.3j), 3, signal=signal)
    assert np.allclose(complex_fit, fitted * np.exp(0.3j))


def test_baseline_poly_refuses_bad_input():
    with pytest.raises(ValueError):
        P.baseline_poly(np.ones(100), 3, signal=np.ones(100))
    with pytest.raises(ValueError):
        P.baseline_poly(np.ones(100), 3, x=np.ones(10))


def test_region_spec_margin_does_not_depend_on_position():
    n = 8192
    x = np.arange(n)
    widths = []
    for centre in (300, 4096, 7900):
        l = np.array(P.region_spec(1 / (1 + ((x - centre) / 20) ** 2)))
        assert l.min() >= 0 and l.max() < n
        widths.append(l.max() - l.min())
    assert len(set(widths)) == 1
