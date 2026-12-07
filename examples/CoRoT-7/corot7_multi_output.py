"""Fit four CoRoT-7 activity indicators with a shared periodic node."""

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from artgpn import Network, mean, node, weight

FloatArray = NDArray[np.float64]
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
PLOT_PATH = OUTPUT_DIR / "corot7_multi_output_fit.png"


def standardize(
    values: FloatArray, errors: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Center and scale a series and propagate its uncertainties."""
    scale = values.std()
    if scale == 0:
        raise ValueError("cannot standardize a constant series")
    return (values - values.mean()) / scale, errors / scale


def load_data() -> tuple[FloatArray, ...]:
    """Load the first 20 rows of the bundled CoRoT-7 data set."""
    data_path = BASE_DIR / "corot7_data.rdb"
    arrays = np.loadtxt(
        data_path,
        skiprows=1,
        max_rows=20,
        unpack=True,
        usecols=(0, 1, 2, 3, 4, 5, 6, 7, 8),
    )
    return tuple(np.asarray(array, dtype=float) for array in arrays)


def plot_predictions(
    time: FloatArray,
    values: Sequence[FloatArray],
    errors: Sequence[FloatArray],
    prediction_time: FloatArray,
    predictions: Sequence[tuple[FloatArray, FloatArray]],
    output: Path,
) -> None:
    """Save all four fitted time series in one clearly labelled figure."""
    labels = (
        "RV (m/s)",
        "Standardized FWHM",
        "Standardized BIS",
        "Standardized log R'HK",
    )
    figure, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
    figure.suptitle("CoRoT-7 shared-period Gaussian-process fit")
    for axis, observed, uncertainty, prediction, label in zip(
        axes, values, errors, predictions, labels
    ):
        predicted, predicted_std = prediction
        axis.fill_between(
            prediction_time,
            predicted - predicted_std,
            predicted + predicted_std,
            color="0.75",
            alpha=0.6,
        )
        axis.plot(prediction_time, predicted, "k--", linewidth=1.5)
        axis.errorbar(time, observed, uncertainty, fmt="b.")
        axis.set_ylabel(label)
    axes[-1].set_xlabel("Time")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main() -> None:
    """Evaluate the model likelihood and save its multi-output prediction."""
    time, rv, rv_error, fwhm, fwhm_error, bis, bis_error, rhk, rhk_error = (
        load_data()
    )
    standardized_fwhm, standardized_fwhm_error = standardize(fwhm, fwhm_error)
    standardized_bis, standardized_bis_error = standardize(bis, bis_error)
    standardized_rhk, standardized_rhk_error = standardize(rhk, rhk_error)
    values = (rv, standardized_fwhm, standardized_bis, standardized_rhk)
    errors = (
        rv_error,
        standardized_fwhm_error,
        standardized_bis_error,
        standardized_rhk_error,
    )

    process = Network(
        1,
        time,
        rv,
        rv_error,
        standardized_fwhm,
        standardized_fwhm_error,
        standardized_bis,
        standardized_bis_error,
        standardized_rhk,
        standardized_rhk_error,
    )
    nodes = [node.Periodic(20, 0.5)]
    weights = [
        weight.SquaredExponential(10.0, 1.0),
        weight.SquaredExponential(2.0, 5.0),
        weight.SquaredExponential(3.0, 20.0),
        weight.SquaredExponential(5.0, 30.0),
    ]
    means = [mean.Constant(float(np.mean(series))) for series in values]
    jitters = [float(np.std(series)) for series in values]

    log_likelihood = process.log_likelihood(nodes, weights, means, jitters)
    print(f"log likelihood: {log_likelihood:.6f}")

    prediction_time = np.linspace(time.min() - 5, time.max() + 5, 600)
    predictions = []
    for dataset in range(1, 5):
        predicted, predicted_std, _ = process.prediction(
            nodes,
            weights,
            means,
            jitters,
            time=prediction_time,
            dataset=dataset,
        )
        predictions.append((predicted, predicted_std))
    plot_predictions(
        time,
        values,
        errors,
        prediction_time,
        predictions,
        PLOT_PATH,
    )
    print(f"wrote {PLOT_PATH}")


if __name__ == "__main__":
    main()
