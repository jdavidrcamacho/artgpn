"""Sample the joint solar-activity model with emcee.

Generated chains, summaries, and figures are written to ``Sun/output``.
Run this long example before ``summarize_solar_activity.py``.
"""

# flake8: noqa: E402 -- set the OpenMP environment before numeric imports.

import argparse
import os
import sys
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")

import corner
import emcee
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from artgpn import Network
from examples.Sun.priors import Distribution
from examples.Sun.workflow import (
    CHAIN_PATH,
    PARAMETER_LABELS,
    PLOT_PATHS,
    default_priors,
    draw_from_prior,
    ensure_output_dir,
    load_solar_data,
    log_prior,
    model_components,
)

FloatArray = NDArray[np.float64]


@dataclass
class LogProbability:
    """Pickle-safe posterior callable for multiprocessing workers."""

    process: Network
    priors: Sequence[Distribution]

    def __call__(self, parameters: FloatArray) -> float:
        """Evaluate the normalized prior plus GP log likelihood."""
        prior_value = log_prior(parameters, self.priors)
        if not np.isfinite(prior_value):
            return float("-inf")
        nodes, weights, means, jitters = model_components(parameters)
        return prior_value + self.process.log_likelihood(
            nodes, weights, means, jitters
        )


def plot_observations(
    time: FloatArray,
    values: Sequence[FloatArray],
    errors: Sequence[FloatArray],
    output: Path,
) -> None:
    """Plot the three observed solar activity time series."""
    labels = ("RV (m/s)", "BIS (m/s)", "FWHM (m/s)")
    figure, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for axis, series, uncertainty, label in zip(axes, values, errors, labels):
        axis.errorbar(time, series, uncertainty, fmt=".k")
        axis.set_ylabel(label)
    axes[-1].set_xlabel("Time (BJD - 2400000)")
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def save_corner(
    samples: FloatArray, labels: Sequence[str], output: Path
) -> None:
    """Save a consistently styled corner plot."""
    figure = corner.corner(
        samples,
        labels=labels,
        color="black",
        bins=50,
        quantiles=(0.16, 0.5, 0.84),
        smooth=True,
        smooth1d=True,
        show_titles=True,
        plot_density=True,
        plot_contours=True,
        fill_contours=True,
        plot_datapoints=False,
    )
    figure.savefig(output, dpi=150)
    plt.close(figure)


def chain_window(sampler: emcee.EnsembleSampler) -> tuple[int, int]:
    """Choose safe burn-in and thinning values for the available chain."""
    if sampler.iteration < 2:
        return 0, 1
    autocorrelation = np.asarray(sampler.get_autocorr_time(tol=0))
    if not np.all(np.isfinite(autocorrelation)) or np.any(
        autocorrelation <= 0
    ):
        return sampler.iteration // 2, 1
    burn_in = min(int(2 * np.max(autocorrelation)), sampler.iteration - 1)
    thin = max(1, int(0.5 * np.min(autocorrelation)))
    return burn_in, thin


def run_sampler(
    max_iterations: int = 1_000_000,
    processes: int = 4,
    check_interval: int = 5_000,
    seed: int | None = None,
) -> emcee.EnsembleSampler:
    """Run emcee until convergence or the configured iteration limit."""
    if max_iterations <= 0 or processes <= 0 or check_interval <= 0:
        raise ValueError(
            "iteration, process, and check values must be positive"
        )

    ensure_output_dir()
    time, rv, rv_error, bis, bis_error, fwhm, fwhm_error = load_solar_data()
    values = (rv, bis, fwhm)
    errors = (rv_error, bis_error, fwhm_error)
    plot_observations(time, values, errors, PLOT_PATHS["observations"])

    process = Network(1, time, rv, rv_error, bis, bis_error, fwhm, fwhm_error)
    priors = default_priors()
    generator = np.random.default_rng(seed)

    log_probability = LogProbability(process, priors)

    dimensions = len(PARAMETER_LABELS)
    walkers = 2 * dimensions
    initial = np.asarray(
        [draw_from_prior(priors, generator) for _ in range(walkers)]
    )
    backend = emcee.backends.HDFBackend(CHAIN_PATH)
    backend.reset(walkers, dimensions)

    with Pool(processes) as pool:
        sampler = emcee.EnsembleSampler(
            walkers,
            dimensions,
            log_probability,
            backend=backend,
            pool=pool,
        )
        for _ in sampler.sample(
            initial, iterations=max_iterations, progress=True
        ):
            if sampler.iteration % check_interval:
                continue
            autocorrelation = sampler.get_autocorr_time(tol=0)
            burn_in, thin = chain_window(sampler)
            samples = sampler.get_chain(discard=burn_in, flat=True, thin=thin)
            checkpoint = (
                PLOT_PATHS["parameter_corner"].parent
                / f"sun_activity_checkpoint_{sampler.iteration:07d}.png"
            )
            save_corner(samples, PARAMETER_LABELS, checkpoint)
            if np.all(autocorrelation * 25 < sampler.iteration):
                break

    burn_in, thin = chain_window(sampler)
    samples = sampler.get_chain(discard=burn_in, flat=True, thin=thin)
    save_corner(samples, PARAMETER_LABELS, PLOT_PATHS["parameter_corner"])
    return sampler


def parse_args() -> argparse.Namespace:
    """Parse command-line controls for the long-running sampler."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=1_000_000)
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--check-interval", type=int, default=5_000)
    parser.add_argument("--seed", type=int)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run_sampler(
        max_iterations=arguments.iterations,
        processes=arguments.processes,
        check_interval=arguments.check_interval,
        seed=arguments.seed,
    )
