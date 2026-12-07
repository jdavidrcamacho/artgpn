"""Summarize and plot the saved solar-activity emcee chain."""

# flake8: noqa: E402 -- direct execution needs the repository on sys.path.

import sys
from pathlib import Path
from typing import Sequence

import corner
import emcee
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from artgpn import Network
from artgpn.utils import rms
from examples.Sun.workflow import (
    CHAIN_PATH,
    PARAMETER_LABELS,
    PLOT_PATHS,
    SUMMARY_PATH,
    credible_intervals,
    default_priors,
    ensure_output_dir,
    load_solar_data,
    log_prior,
    model_components,
)

FloatArray = NDArray[np.float64]


def load_chain() -> tuple[FloatArray, FloatArray, int, int, int]:
    """Load flattened samples and log posterior from the emcee backend."""
    if not CHAIN_PATH.exists():
        raise FileNotFoundError(
            f"missing {CHAIN_PATH}; run sample_solar_activity.py first"
        )
    sampler = emcee.backends.HDFBackend(CHAIN_PATH, read_only=True)
    autocorrelation = sampler.get_autocorr_time(tol=0)
    burn_in = int(2 * np.max(autocorrelation))
    thin = max(1, int(0.5 * np.min(autocorrelation)))
    samples = sampler.get_chain(discard=burn_in, flat=True, thin=thin)
    log_posterior = sampler.get_log_prob(discard=burn_in, flat=True, thin=thin)
    return samples, log_posterior, sampler.iteration, burn_in, thin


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


def predict_outputs(
    process: Network, parameters: FloatArray, prediction_time: FloatArray
) -> tuple[tuple[FloatArray, FloatArray], ...]:
    """Return predicted means and standard deviations for all three outputs."""
    nodes, weights, means, jitters = model_components(parameters)
    predictions = []
    for dataset in range(1, 4):
        predicted, uncertainty, _ = process.prediction(
            nodes,
            weights,
            means,
            jitters,
            time=prediction_time,
            dataset=dataset,
        )
        predictions.append((predicted, uncertainty))
    return tuple(predictions)


def plot_joint_fit(
    time: FloatArray,
    values: Sequence[FloatArray],
    errors: Sequence[FloatArray],
    prediction_time: FloatArray,
    predictions: Sequence[tuple[FloatArray, FloatArray]],
    title: str,
    output: Path,
) -> None:
    """Plot the joint RV, BIS, and FWHM posterior prediction."""
    labels = ("RV (m/s)", "BIS (m/s)", "FWHM (m/s)")
    figure, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    figure.suptitle(title)
    for axis, observed, error, prediction, label in zip(
        axes, values, errors, predictions, labels
    ):
        predicted, uncertainty = prediction
        axis.fill_between(
            prediction_time,
            predicted - uncertainty,
            predicted + uncertainty,
            color="tab:red",
            alpha=0.25,
        )
        axis.plot(prediction_time, predicted, color="tab:red")
        axis.errorbar(time, observed, error, fmt=".k")
        axis.set_ylabel(label)
    axes[-1].set_xlabel("Time (BJD - 2400000)")
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def plot_residuals(
    time: FloatArray,
    observed: FloatArray,
    errors: FloatArray,
    prediction_time: FloatArray,
    prediction: FloatArray,
    training_prediction: FloatArray,
    label: str,
    output: Path,
) -> float:
    """Plot one fitted series and its residuals, returning residual RMS."""
    residual = observed - training_prediction
    residual_rms = rms(residual)
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(12, 7),
        sharex=True,
        gridspec_kw={"height_ratios": (3, 1)},
    )
    axes[0].set_title(f"{label} fit")
    axes[0].errorbar(time, observed, errors, fmt=".k")
    axes[0].plot(prediction_time, prediction, color="tab:red")
    axes[0].set_ylabel(f"{label} (m/s)")
    axes[1].set_title(f"Residuals (RMS: {residual_rms:.3f} m/s)")
    axes[1].plot(time, residual, ".k")
    axes[1].axhline(0, linestyle="--", color="tab:blue")
    axes[1].set_ylabel("Residual (m/s)")
    axes[1].set_xlabel("Time (BJD - 2400000)")
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)
    return residual_rms


def write_summary(
    iterations: int,
    burn_in: int,
    thin: int,
    intervals: FloatArray,
    map_parameters: FloatArray,
    map_log_posterior: float,
    residual_rms: Sequence[float],
) -> None:
    """Write a human-readable summary of posterior and residual statistics."""
    with SUMMARY_PATH.open("w", encoding="utf-8") as stream:
        print(f"iterations: {iterations}", file=stream)
        print(f"burn-in: {burn_in}", file=stream)
        print(f"thin: {thin}", file=stream)
        print("\nPosterior medians (+upper, -lower):", file=stream)
        for label, (median, upper, lower) in zip(PARAMETER_LABELS, intervals):
            print(
                f"{label}: {median:.8g} +{upper:.8g} -{lower:.8g}",
                file=stream,
            )
        print("\nMaximum-a-posteriori sample:", file=stream)
        for label, value in zip(PARAMETER_LABELS, map_parameters):
            print(f"{label}: {value:.8g}", file=stream)
        print(f"log posterior: {map_log_posterior:.8g}", file=stream)
        print("\nResidual RMS:", file=stream)
        for label, value in zip(("RV", "BIS", "FWHM"), residual_rms):
            print(f"{label}: {value:.8g} m/s", file=stream)


def main() -> None:
    """Generate posterior summaries and clearly named diagnostic plots."""
    ensure_output_dir()
    samples, log_posterior, iterations, burn_in, thin = load_chain()
    priors = default_priors()
    log_likelihood = np.asarray(
        [
            posterior - log_prior(parameters, priors)
            for parameters, posterior in zip(samples, log_posterior)
        ]
    )

    save_corner(
        np.column_stack((samples, log_posterior)),
        (*PARAMETER_LABELS, "log_posterior"),
        PLOT_PATHS["posterior_corner"],
    )
    save_corner(
        np.column_stack((samples, log_likelihood)),
        (*PARAMETER_LABELS, "log_likelihood"),
        PLOT_PATHS["likelihood_corner"],
    )

    intervals = credible_intervals(samples)
    median_parameters = intervals[:, 0]
    map_index = int(np.argmax(log_posterior))
    map_parameters = samples[map_index]

    time, rv, rv_error, bis, bis_error, fwhm, fwhm_error = load_solar_data()
    values = (rv, bis, fwhm)
    errors = (rv_error, bis_error, fwhm_error)
    process = Network(1, time, rv, rv_error, bis, bis_error, fwhm, fwhm_error)
    prediction_time = np.linspace(time.min() - 5, time.max() + 5, 1_000)

    median_predictions = predict_outputs(
        process, median_parameters, prediction_time
    )
    plot_joint_fit(
        time,
        values,
        errors,
        prediction_time,
        median_predictions,
        "Posterior median fit",
        PLOT_PATHS["median_fit"],
    )
    map_predictions = predict_outputs(process, map_parameters, prediction_time)
    plot_joint_fit(
        time,
        values,
        errors,
        prediction_time,
        map_predictions,
        "Maximum-a-posteriori fit",
        PLOT_PATHS["map_fit"],
    )

    training_predictions = predict_outputs(process, map_parameters, time)
    residual_rms = []
    for index, (label, observed, error, plot_key) in enumerate(
        zip(
            ("RV", "BIS", "FWHM"),
            values,
            errors,
            ("rv_residuals", "bis_residuals", "fwhm_residuals"),
        )
    ):
        residual_rms.append(
            plot_residuals(
                time,
                observed,
                error,
                prediction_time,
                map_predictions[index][0],
                training_predictions[index][0],
                label,
                PLOT_PATHS[plot_key],
            )
        )

    write_summary(
        iterations,
        burn_in,
        thin,
        intervals,
        map_parameters,
        float(log_posterior[map_index]),
        residual_rms,
    )
    print(f"Wrote solar example results to {SUMMARY_PATH.parent}")


if __name__ == "__main__":
    main()
