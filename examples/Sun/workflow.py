"""Shared data, model, prior, and output helpers for the solar example."""

from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from artgpn import mean, node, weight

from .priors import Distribution, create_priors

FloatArray = NDArray[np.float64]
ModelComponents = tuple[
    list[node.nodeFunction],
    list[weight.weightFunction],
    list[mean.MeanModel],
    list[float],
]

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
CHAIN_PATH = OUTPUT_DIR / "sun_activity_chain.h5"
SUMMARY_PATH = OUTPUT_DIR / "sun_activity_summary.txt"

PLOT_PATHS = {
    "observations": OUTPUT_DIR / "sun_activity_observations.png",
    "parameter_corner": OUTPUT_DIR / "sun_activity_parameter_corner.png",
    "posterior_corner": OUTPUT_DIR / "sun_activity_posterior_corner.png",
    "likelihood_corner": OUTPUT_DIR / "sun_activity_likelihood_corner.png",
    "median_fit": OUTPUT_DIR / "sun_activity_median_fit.png",
    "map_fit": OUTPUT_DIR / "sun_activity_map_fit.png",
    "rv_residuals": OUTPUT_DIR / "sun_activity_rv_residuals.png",
    "bis_residuals": OUTPUT_DIR / "sun_activity_bis_residuals.png",
    "fwhm_residuals": OUTPUT_DIR / "sun_activity_fwhm_residuals.png",
}

PARAMETER_LABELS = (
    "node_decay_scale",
    "rotation_period",
    "periodic_scale",
    "rv_weight",
    "bis_weight",
    "fwhm_weight",
    "rv_slope",
    "rv_offset",
    "bis_slope",
    "bis_offset",
    "fwhm_slope",
    "fwhm_offset",
    "rv_jitter",
    "bis_jitter",
    "fwhm_jitter",
)


def ensure_output_dir() -> Path:
    """Create and return the directory used for generated example artifacts."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR


def load_solar_data() -> tuple[FloatArray, ...]:
    """Load time, RV, BIS, and FWHM values and their uncertainties."""
    data_path = BASE_DIR / "sun50points.txt"
    arrays = np.loadtxt(
        data_path,
        skiprows=1,
        unpack=True,
        usecols=(0, 1, 2, 7, 8, 9, 10),
    )
    return tuple(np.asarray(array, dtype=float) for array in arrays)


def draw_from_prior(
    priors: Sequence[Distribution], rng: np.random.Generator | None = None
) -> FloatArray:
    """Draw one parameter vector, enforcing decay scale > half the period."""
    generator = np.random.default_rng() if rng is None else rng
    period = priors[2].ppf(generator.random())
    decay_prior = priors[1]
    lower_cdf = decay_prior.cdf(0.5 * period)
    probability = generator.uniform(lower_cdf, 1.0)
    decay_scale = decay_prior.ppf(probability)
    indices = (3, 4, 6, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18)
    remaining = [priors[index].ppf(generator.random()) for index in indices]
    return np.asarray([decay_scale, period, *remaining], dtype=float)


def log_prior(parameters: ArrayLike, priors: Sequence[Distribution]) -> float:
    """Evaluate the normalized prior for the 15 fitted parameters."""
    values = np.asarray(parameters, dtype=float)
    if values.shape != (len(PARAMETER_LABELS),):
        raise ValueError(f"expected {len(PARAMETER_LABELS)} parameters")
    decay_scale, period = values[:2]
    if decay_scale < 0.5 * period:
        return float("-inf")

    log_survival = priors[1].logsf(0.5 * period)
    if not np.isfinite(log_survival):
        return float("-inf")
    selected_priors = (
        priors[1],
        priors[2],
        priors[3],
        priors[4],
        priors[6],
        priors[8],
        priors[10],
        priors[11],
        priors[12],
        priors[13],
        priors[14],
        priors[15],
        priors[16],
        priors[17],
        priors[18],
    )
    terms = [
        distribution.logpdf(value)
        for distribution, value in zip(selected_priors, values)
    ]
    terms[0] -= log_survival
    total = float(np.sum(terms))
    return total if np.isfinite(total) else float("-inf")


def model_components(parameters: ArrayLike) -> ModelComponents:
    """Convert a 15-value parameter vector into artgpn model components."""
    values = np.asarray(parameters, dtype=float)
    if values.shape != (len(PARAMETER_LABELS),):
        raise ValueError(f"expected {len(PARAMETER_LABELS)} parameters")
    decay, period, periodic, rv_weight, bis_weight, fwhm_weight = values[:6]
    rv_slope, rv_offset, bis_slope, bis_offset, fwhm_slope, fwhm_offset = (
        values[6:12]
    )
    return (
        [node.QuasiPeriodic(decay, period, periodic)],
        [
            weight.Constant(rv_weight),
            weight.Constant(bis_weight),
            weight.Constant(fwhm_weight),
        ],
        [
            mean.Linear(rv_slope, rv_offset),
            mean.Linear(bis_slope, bis_offset),
            mean.Linear(fwhm_slope, fwhm_offset),
        ],
        values[12:15].tolist(),
    )


def credible_intervals(samples: FloatArray) -> FloatArray:
    """Return median, upper error, and lower error for each sample column."""
    if samples.ndim != 2 or samples.shape[0] == 0:
        raise ValueError("samples must be a non-empty two-dimensional array")
    lower, median, upper = np.percentile(samples, (16, 50, 84), axis=0)
    return np.column_stack((median, upper - median, median - lower))


def default_priors() -> list[Distribution]:
    """Build the prior objects for the bundled solar data."""
    return create_priors(load_solar_data())
