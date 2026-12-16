"""Wavelet denoising runs on current NumPy (np.int and ragged-copy regressions) and removes noise."""

import numpy as np

from desperate import wavelet


def spectrum(noise, seed=0):
    x = np.arange(4096)
    clean = sum(a / (1 + ((x - c) / 12) ** 2) for a, c in [(1.0, 1500), (0.5, 2600)])
    return clean, clean + noise * np.random.default_rng(seed).standard_normal(x.size)


def test_wavelet_denoise_1d_removes_noise():
    clean, noisy = spectrum(0.02)
    region = wavelet.region_spec(noisy)
    out, _, _ = wavelet.wavelet_denoise(5, noisy, region)
    assert np.std(out - clean) < 0.5 * np.std(noisy - clean)


def test_wavelet_denoise_2d_runs_and_keeps_the_input_coefficients():
    rng = np.random.default_rng(0)
    m = rng.standard_normal((128, 256))
    m[60:70, 100:140] += 5
    out, coeffin, coeffs = wavelet.wavelet_denoise2(2, m, 0)
    assert out.shape == m.shape
    assert not np.array_equal(coeffin[0][1][0], coeffs[0][1][0])  # a real copy, taken before thresholding
