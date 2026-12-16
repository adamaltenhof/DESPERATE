"""Multi-exponential inversion recovers known relaxation times."""

import numpy as np
import pytest

from desperate import relaxation as R


def test_rmea1d_finds_two_components():
    t = np.logspace(-4, 0, 150)
    tau = np.logspace(-4, 1, 80)
    m = 0.7 * np.exp(-t / 0.003) + 0.3 * np.exp(-t / 0.08)
    f, mc = R.rmea1d(t, m, tau, 0.01)
    assert np.max(np.abs(mc - m)) < 0.02
    peaks = tau[[i for i in range(1, tau.size - 1) if f[i] > f[i - 1] and f[i] >= f[i + 1] and f[i] > 0.05 * f.max()]]
    assert any(abs(np.log10(p / 0.003)) < 0.2 for p in peaks)
    assert any(abs(np.log10(p / 0.08)) < 0.2 for p in peaks)


def test_rmea2d_fits_and_checks_orientation():
    t1, t2 = np.logspace(-3, 0.5, 20), np.logspace(-4, 0, 60)
    tau1, tau2 = np.logspace(-3, 1, 16), np.logspace(-4, 1, 18)
    m = np.outer(np.exp(-t1 / 0.05), np.exp(-t2 / 0.01)).T  # shape (len(t2), len(t1))
    f, mc = R.rmea2d(t1, t2, m, tau1, tau2, 8, 10, 0.01)
    assert f.shape == (tau2.size, tau1.size)
    assert np.max(np.abs(mc - m)) < 0.05
    with pytest.raises(ValueError):
        R.rmea2d(t1, t2, m.T, tau1, tau2, 8, 10, 0.01)


def test_lcurve_returns_norms_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    t = np.logspace(-4, 0, 100)
    tau = np.logspace(-4, 1, 50)
    n, rn = R.Lcurve(t, np.exp(-t / 0.01), tau, [0.01, 0.1, 1.0])
    assert len(n) == len(rn) == 3
    assert not any(tmp_path.iterdir())
