import numpy as np
import pytest

from voxmorph.exceptions import ConfigError
from voxmorph.features.window import get_window, hamming, hann


def test_hann_length() -> None:
    assert hann(512).shape == (512,)


def test_symmetric_hann_endpoints_are_zero() -> None:
    w = hann(65, periodic=False)
    assert w[0] == pytest.approx(0.0, abs=1e-12)
    assert w[-1] == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(w, w[::-1])


def test_periodic_hann_is_cola_at_half_overlap() -> None:
    # A periodic Hann with 50% overlap sums to a constant (COLA).
    n = 256
    w = hann(n, periodic=True)
    hop = n // 2
    acc = np.zeros(2 * n)
    for start in range(0, n + 1, hop):
        acc[start : start + n] += w
    mid = acc[n : n + hop]
    assert np.allclose(mid, mid[0])


def test_window_length_one() -> None:
    assert np.array_equal(hann(1), np.ones(1))
    assert np.array_equal(hamming(1), np.ones(1))


def test_get_window_dispatch() -> None:
    assert np.array_equal(get_window("hann", 32), hann(32))
    with pytest.raises(ConfigError):
        get_window("blackman", 32)
