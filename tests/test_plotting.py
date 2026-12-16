"""Debugging plots stop the script only when asked to; mesh draws a proper 3D wireframe."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from desperate import denoise, plotting


def teardown_function():
    plt.close("all")


def test_contour_stops_by_default_and_continues_on_request():
    m = np.outer(np.hanning(20), np.hanning(30))
    with pytest.raises(SystemExit):
        plotting.contour(m)
    plotting.contour(m, stop=False)


def test_mesh_draws_rows_along_y_and_checks_axes():
    z = np.random.default_rng(0).standard_normal((40, 300)) + 1j
    ax = plotting.mesh(z, x=np.linspace(-150, 150, 300), y=np.linspace(9.3, 9.4, 40), stop=False)
    assert ax.name == "3d"
    with pytest.raises(ValueError):
        plotting.mesh(z, x=np.linspace(9.3, 9.4, 40), y=np.linspace(-150, 150, 300), stop=False)


def test_mphase_returns_phases_without_stopping():
    spec = np.fft.fftshift(np.fft.fft(np.exp(1j * 0.2 * np.arange(256))))
    assert len(plotting.mphase(spec, stop=False)) == 4
    with pytest.raises(SystemExit):
        plotting.mphase(spec)


def test_cadzow_plot_stops_only_when_asked():
    fid = np.exp(1j * 0.3 * np.arange(256)) * np.exp(-np.arange(256) / 60)
    with pytest.raises(SystemExit):
        denoise.cadzow(fid.copy(), plot="yes")
    assert denoise.cadzow(fid.copy(), plot="yes", stop=False).shape == (256,)
