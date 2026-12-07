"""Tests for mean models and public utility functions."""

import numpy as np
import pytest

from artgpn import mean
from artgpn.utils import keplerian, phase_folding, scale, semi_amplitude, wrms


def test_linear_mean_uses_documented_intercept():
    """The intercept is defined at t=0, independent of the input batch."""
    time = np.array([2.0, 3.0])
    assert np.allclose(mean.Linear(2, 3)(time), [7, 9])


def test_trigonometric_means_have_four_parameters():
    """Amplitude, period, phase, and displacement are all parameters."""
    time = np.array([0.0, 0.5])
    assert mean.Sine._parsize == 4
    assert mean.Cosine._parsize == 4
    assert np.allclose(mean.Cosine(2, 1, 0, 3)(time), [5, 1])


def test_keplerian_phase_is_independent_of_input_start():
    """An explicit orbital phase has a fixed global interpretation."""
    time = np.linspace(2, 5, 7)
    _, whole = keplerian(3, 2, 0.4, 0.2, phi=0.7, t=time)
    _, subset = keplerian(3, 2, 0.4, 0.2, phi=0.7, t=time[2:])
    assert np.allclose(whole[2:], subset)
    assert np.allclose(mean.Keplerian(3, 2, 0.4, 0.2, 0.7)(time), whole)


@pytest.mark.parametrize("period,eccentricity", [(0, 0.1), (1, -0.1), (1, 1)])
def test_keplerian_rejects_invalid_orbits(period, eccentricity):
    """Only positive-period elliptical orbits are supported."""
    with pytest.raises(ValueError):
        keplerian(P=period, e=eccentricity, t=np.arange(3))


def test_semi_amplitude_runs_on_numpy_two():
    """The utility no longer calls the removed numpy.float alias."""
    assert np.isfinite(semi_amplitude(1, 1, 1, 0.1))


def test_phase_folding_returns_sorted_arrays():
    """Phase folding preserves aligned NumPy arrays."""
    phase, values, errors = phase_folding(
        np.array([2.0, 0.0, 1.0]), np.array([2, 0, 1]), None, 3
    )
    assert isinstance(phase, np.ndarray)
    assert np.array_equal(values, [0, 1, 2])
    assert np.array_equal(errors, [0, 0, 0])


def test_scale_rejects_constant_data():
    """Constant data cannot be standardized to unit variance."""
    with pytest.raises(ValueError):
        scale(np.ones(3), np.ones(3))


def test_wrms_validates_weights():
    """Weighted RMS requires aligned, non-negative weights."""
    with pytest.raises(ValueError):
        wrms(np.arange(3), np.ones(2))
    with pytest.raises(ValueError):
        wrms(np.arange(3), np.array([1, -1, 1]))
