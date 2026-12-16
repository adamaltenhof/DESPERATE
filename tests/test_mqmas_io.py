"""MQMAS shearing without the hidden phase, and TopSpin axes read without changing folder."""

import os

import numpy as np
import pytest
from conftest import simulation, write_acqus

from desperate import io, mqmas
from desperate import processing as P


def test_mqproc_matches_the_simulation_scripts_processing(tmp_path, monkeypatch):
    """The inline processing in simulations/MQMAS_proc.py never had the sign flip."""
    from desperate import simpson as S

    fid, sw = S.read(simulation("MQMAS_echo_sync.fid"))
    np1, np2, zf1, zf2, dwt1 = 128, 1024, 512, 4096, 100e-6
    data = np.reshape(fid / np.max(fid), (np1, np2))
    monkeypatch.chdir(tmp_path)
    write_acqus(tmp_path, sw, in0=dwt1)
    keep = data.copy()
    new = mqmas.mqproc(data, SH=-7 / 9, zf1=zf1, zf2=zf2, lb1=50, lb2=17)
    assert np.array_equal(data, keep)

    d = data * P.gauss(np.ones(np1), 50, c=0)[:, None]
    s1 = np.array([P.fft(r) for r in d])
    freq2 = np.linspace(-sw / 2, sw / 2, zf2)
    t1 = np.arange(np1) * dwt1
    s1 = s1 * np.exp(1j * -7 / 9 * 2 * np.pi * np.outer(t1, freq2))
    for i in range(np1):
        s1[i] = np.fft.fft(P.gauss(np.fft.ifft(s1[i]), 17, c=(np2 / 2) / zf2), zf2)
    inline = np.array([P.fft(c) for c in s1.T]).T
    assert np.max(np.abs(new - inline)) / np.max(np.abs(inline)) < 2e-3
    assert np.corrcoef(new.real.ravel(), inline.real.ravel())[0, 1] > 0.9999


def test_mqproc_q_shear_needs_an_even_zero_fill(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_acqus(tmp_path, 10000, in0=1e-4)
    with pytest.raises(ValueError):
        mqmas.mqproc(np.ones((16, 64), complex), q=3, zf1=33, zf2=64)


def test_frequency_axes_read_pdata_without_changing_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sw, offset, sf, in0 = 50000.0, 120.0, 100.0, 1e-4
    write_acqus(tmp_path, sw, in0=in0)
    (tmp_path / "pdata" / "1").mkdir(parents=True)
    for name in ("procs", "proc2s"):
        (tmp_path / "pdata" / "1" / name).write_text(f"##$OFFSET= {offset}\n##$SF= {sf}\n")
    f2 = io.freq_axis_f2(np.zeros(1024))
    off = ((offset * sf) - sw / 2) * 1e-3
    assert np.allclose(f2, np.linspace(-sw / 2e3 + off, sw / 2e3 + off, 1024))
    assert np.allclose(io.freq_axis_f2(np.zeros(1024), unit="ppm"), f2 * 1e3 / sf)
    sw1 = 1 / in0
    off1 = ((offset * sf) - sw1 / 2) * 1e-3
    assert np.allclose(io.freq_axis_f1(np.zeros(256)), np.linspace(-sw1 / 2e3 + off1, sw1 / 2e3 + off1, 256))
    assert os.getcwd() == str(tmp_path)


def test_read_acqus(tmp_path):
    write_acqus(tmp_path, 12345.5, decim=40)
    a = io.read_acqus(tmp_path / "acqus")
    assert a["SW_h"] == 12345.5 and a["DECIM"] == 40.0 and "D" not in a
