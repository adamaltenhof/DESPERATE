"""coadd: cutting an echo train, cross-correlation alignment, and agreement with the original coadd."""

import os

import numpy as np
from conftest import example, write_acqus

from desperate import cpmg, io
from desperate import functions as legacy

SW, D3, D6, TP, L22, DECIM = 100000, 1e-5, 0.00098, 8, 10, 5
N_ECHO = 101  # round((d6 + 2*d3 + 2e-6 + tp*1e-6) / dw)


def echo_train(shifts, seed=0):
    rng = np.random.default_rng(seed)
    k = np.arange(N_ECHO)
    base = np.exp(-(((k - 50) / 4.0) ** 2)) * np.exp(1j * 0.4)
    echoes = [np.roll(base, s) * np.exp(-i / 20) for i, s in enumerate(shifts)]
    lead_in = rng.standard_normal(2 * DECIM - 1) * 0.01
    return np.concatenate([lead_in] + echoes)


def setup_acqus(folder):
    write_acqus(folder, SW, d=[0, 0, 0, D3, 0, 0, D6], l=[1] * 22 + [L22], p=[0] * 11 + [TP], decim=DECIM)


def test_cross_correlation_realigns_shifted_echoes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    setup_acqus(tmp_path)
    shifts = [0, 3, -2, 5, -4, 1, 0, -3, 2, 4]
    fid = echo_train(shifts)
    keep = fid.copy()
    aligned, summed = cpmg.coadd(fid, al="yes")
    plain, unaligned = cpmg.coadd(fid)
    assert aligned.shape == (N_ECHO, L22)
    assert len({int(np.argmax(np.abs(aligned[:, i]))) for i in range(L22)}) == 1
    assert np.max(np.abs(summed)) > np.max(np.abs(unaligned))
    assert np.array_equal(fid, keep)  # input not modified


def test_strip_filter_removes_the_lead_in(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    setup_acqus(tmp_path)
    fid = echo_train([0] * L22)
    stripped, _ = cpmg.coadd(fid)
    assert int(np.argmax(np.abs(stripped[:, 0]))) == 50


def test_coadd_matches_the_original_on_real_data():
    for folder in [("1D_119Sn_CPMG_Static", "10"), ("1D_195Pt_CPMG_MAS", "50")]:
        path = example(*folder)
        cwd = os.getcwd()
        try:
            os.chdir(path)
            fid = io.load_fid("fid")
            new = cpmg.coadd(fid)
            old = legacy.coadd(fid.copy())
        finally:
            os.chdir(cwd)
        assert all(np.array_equal(a, b) for a, b in zip(new, old))
