"""The SIMPSON reader keeps the real part (the old pandas reader returned imag + i*imag)."""

import numpy as np
import pytest

from desperate import simpson as S


def write_simpson(path, data, sw=1000.0):
    rows = "\n".join(f"{v.real:.8e} {v.imag:.8e}" for v in data)
    path.write_text(f"SIMP\nNP={data.size}\nSW={sw}\nTYPE=FID\nDATA\n{rows}\nEND\n")


def test_read_returns_real_and_imaginary_parts(tmp_path):
    data = np.array([1 + 2j, 3 - 4j, -5 + 6j])
    write_simpson(tmp_path / "x.fid", data)
    fid, sw = S.read(tmp_path / "x.fid")
    assert np.allclose(fid, data) and sw == 1000.0


def test_read_refuses_a_wrong_point_count_and_old_calls(tmp_path):
    f = tmp_path / "x.fid"
    write_simpson(f, np.ones(3, complex))
    f.write_text(f.read_text().replace("NP=3", "NP=4"))
    with pytest.raises(ValueError):
        S.read(f)
    with pytest.raises(ValueError):
        S.read(f, 0.002)  # the old read(name, lb, plot) signature


def test_scale_decay_normalises_and_decays():
    fid = np.full(100, 4.0 + 0j)
    out = S.scale_decay(fid, 100.0, lb=0.5)
    t = np.linspace(0, 1.0, 100)
    assert np.allclose(out, np.exp(-t / 0.5))


def test_read_matches_the_example_simulations():
    from conftest import simulation

    f = simulation("Sn_CPMG_id.fid")
    fid, sw = S.read(f)
    raw = np.loadtxt(f, skiprows=5, max_rows=fid.size)
    assert np.array_equal(fid, raw[:, 0] + 1j * raw[:, 1])
