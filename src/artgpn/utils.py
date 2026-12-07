"""Utility functions for radial-velocity and sampling workflows."""

from multiprocessing import Pool
from types import TracebackType
from typing import Any, Callable, Literal, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def semi_amplitude(
    period: float, Mplanet: float, Mstar: float, ecc: float
) -> float:
    """Calculate radial-velocity semi-amplitude in metres per second.

    ``period`` is in years, ``Mplanet`` in Jupiter masses, and ``Mstar`` in
    solar masses.
    """
    if period <= 0 or Mstar <= 0:
        raise ValueError("period and stellar mass must be positive")
    if not 0 <= ecc < 1:
        raise ValueError("eccentricity must satisfy 0 <= ecc < 1")
    return float(
        28.435
        * np.power(1 / period, 1 / 3)
        * Mplanet
        * np.power(1 / Mstar, 2 / 3)
        / np.sqrt(1 - ecc**2)
    )


def _keplerian_rv(
    t: ArrayLike,
    period: float,
    amplitude: float,
    eccentricity: float,
    longitude: float,
    phase: float,
    offset: float,
) -> FloatArray:
    """Evaluate a Keplerian radial-velocity curve using Newton iteration."""
    if period <= 0:
        raise ValueError("period must be positive")
    if not 0 <= eccentricity < 1:
        raise ValueError("eccentricity must satisfy 0 <= e < 1")
    time = np.asarray(t, dtype=float)
    mean_anomaly = 2 * np.pi * time / period + phase
    reduced = np.remainder(mean_anomaly, 2 * np.pi)
    eccentric_anomaly = np.where(eccentricity < 0.8, reduced, np.pi).astype(
        float
    )
    for _ in range(100):
        residual = (
            eccentric_anomaly
            - eccentricity * np.sin(eccentric_anomaly)
            - reduced
        )
        correction = residual / (1 - eccentricity * np.cos(eccentric_anomaly))
        eccentric_anomaly -= correction
        if np.all(np.abs(correction) < 1e-12):
            break
    else:
        raise RuntimeError("Kepler's equation failed to converge")
    true_anomaly = 2 * np.arctan2(
        np.sqrt(1 + eccentricity) * np.sin(eccentric_anomaly / 2),
        np.sqrt(1 - eccentricity) * np.cos(eccentric_anomaly / 2),
    )
    return offset + amplitude * (
        eccentricity * np.cos(longitude) + np.cos(longitude + true_anomaly)
    )


def keplerian(
    P: float = 365,
    K: float = 0.1,
    e: float = 0,
    w: float = np.pi,
    T: float = 0,
    phi: Optional[float] = None,
    gamma: float = 0,
    t: Optional[ArrayLike] = None,
) -> tuple[FloatArray, FloatArray]:
    """Simulate a Keplerian radial-velocity curve.

    Parameters use days for ``P`` and ``T``, metres per second for ``K`` and
    ``gamma``, radians for ``w`` and ``phi``, and a dimensionless eccentricity
    ``e``. When ``phi`` is supplied it takes precedence over ``T``.
    """
    if t is None:
        raise ValueError("time must be provided")
    if P <= 0:
        raise ValueError("period must be positive")
    time = np.asarray(t, dtype=float)
    phase = -2 * np.pi * T / P if phi is None else phi
    return time, _keplerian_rv(time, P, K, e, w, phase, gamma)


def phase_folding(
    t: ArrayLike, y: ArrayLike, yerr: Optional[ArrayLike], period: float
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Fold and sort a time series at a positive period."""
    if period <= 0:
        raise ValueError("period must be positive")
    time = np.asarray(t)
    values = np.asarray(y)
    errors = np.zeros_like(values) if yerr is None else np.asarray(yerr)
    if time.shape != values.shape or errors.shape != values.shape:
        raise ValueError("t, y, and yerr must have matching shapes")
    order = np.argsort(np.remainder(time / period, 1))
    return (
        np.remainder(time / period, 1)[order],
        values[order],
        errors[order],
    )


def scale(y: ArrayLike, yerr: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Standardize values and propagate their standard uncertainties."""
    values = np.asarray(y, dtype=float)
    errors = np.asarray(yerr, dtype=float)
    if values.shape != errors.shape:
        raise ValueError("y and yerr must have matching shapes")
    standard_deviation = values.std()
    if standard_deviation == 0:
        raise ValueError("cannot scale constant data")
    return (
        (values - values.mean()) / standard_deviation,
        errors / standard_deviation,
    )


def run_mcmc(
    prior_func: Callable[..., Any],
    loglike_func: Callable[..., float],
    iterations: int = 1000,
    sampler: Literal["emcee", "dynesty"] = "emcee",
    threads: int = 4,
    ndim: Optional[int] = None,
) -> Any:
    """Run an emcee ensemble or dynesty dynamic nested sampler.

    Sampler libraries are optional dependencies and imported only when this
    function is called. For dynesty, ``prior_func`` must be a unit-cube prior
    transform and ``ndim`` must be supplied.
    """
    if iterations <= 1 or threads <= 0:
        raise ValueError(
            "iterations must exceed one and threads must be positive"
        )
    if sampler == "emcee":
        import emcee

        dimensions = prior_func().size if ndim is None else ndim
        burn_steps = iterations // 2
        production_steps = iterations - burn_steps
        walkers = max(2 * dimensions, 4)
        initial = np.asarray([prior_func() for _ in range(walkers)])
        with Pool(threads) if threads > 1 else _NullPool() as pool:
            ensemble = emcee.EnsembleSampler(
                walkers,
                dimensions,
                loglike_func,
                pool=None if threads == 1 else pool,
            )
            state = ensemble.run_mcmc(initial, burn_steps, progress=False)
            ensemble.reset()
            ensemble.run_mcmc(state, production_steps, progress=False)
        samples = ensemble.get_chain(flat=True)
        log_probability = ensemble.get_log_prob(flat=True)[:, None]
        return np.hstack((samples, log_probability))
    if sampler == "dynesty":
        if ndim is None:
            raise ValueError("ndim is required for dynesty")
        import dynesty

        if threads == 1:
            nested = dynesty.DynamicNestedSampler(
                loglike_func, prior_func, ndim=ndim, sample="rwalk"
            )
            nested.run_nested(maxiter=iterations)
        else:
            with Pool(threads) as pool:
                nested = dynesty.DynamicNestedSampler(
                    loglike_func,
                    prior_func,
                    ndim=ndim,
                    sample="rwalk",
                    queue_size=threads,
                    pool=pool,
                )
                nested.run_nested(maxiter=iterations)
        return nested.results
    raise ValueError("sampler must be 'emcee' or 'dynesty'")


class _NullPool:
    """No-op context manager used for serial emcee execution."""

    def __enter__(self) -> None:
        """Enter a serial sampling context."""
        return None

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> Literal[False]:
        """Leave the context without suppressing exceptions."""
        return False


def rms(array: ArrayLike) -> float:
    """Return the root mean square deviation from the mean."""
    values = np.asarray(array, dtype=float)
    return float(np.sqrt(np.mean((values - values.mean()) ** 2)))


def wrms(array: ArrayLike, weights: ArrayLike) -> float:
    """Return the weighted root mean square deviation from the mean."""
    values = np.asarray(array, dtype=float)
    selected_weights = np.asarray(weights, dtype=float)
    if values.shape != selected_weights.shape:
        raise ValueError("array and weights must have matching shapes")
    if np.any(selected_weights < 0) or np.sum(selected_weights) <= 0:
        raise ValueError("weights must be non-negative with a positive sum")
    mean = np.average(values, weights=selected_weights)
    return float(
        np.sqrt(
            np.sum(selected_weights * (values - mean) ** 2)
            / np.sum(selected_weights)
        )
    )
