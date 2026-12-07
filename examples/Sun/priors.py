"""Prior definitions for the solar activity example."""

from typing import Protocol, Sequence

import numpy as np
from loguniform import ModifiedLogUniform
from numpy.typing import NDArray
from scipy import stats


class Distribution(Protocol):
    """Operations required from each example prior distribution."""

    def cdf(self, value: float) -> float:
        """Evaluate the cumulative distribution function."""

    def logpdf(self, value: float) -> float:
        """Evaluate the log probability density."""

    def logsf(self, value: float) -> float:
        """Evaluate the log survival function."""

    def ppf(self, probability: float) -> float:
        """Evaluate the inverse cumulative distribution function."""


def create_priors(
    data: Sequence[NDArray[np.float64]],
) -> list[Distribution]:
    """Create prior distributions from the supplied solar observations."""
    time, rv, _, bis, _, fwhm, _ = data
    cadence = np.ediff1d(time).mean()
    duration = np.ptp(time)

    distributions: list[Distribution] = [
        stats.loguniform(0.1, 2 * np.ptp(rv)),
        stats.loguniform(cadence, duration),
        stats.uniform(10, 40),
        stats.loguniform(0.1, 5),
        stats.loguniform(0.1, 2 * np.ptp(rv)),
        stats.loguniform(cadence, 10 * duration),
        stats.loguniform(0.1, 2 * np.ptp(bis)),
        stats.loguniform(cadence, 10 * duration),
        stats.loguniform(0.1, 2 * np.ptp(fwhm)),
        stats.loguniform(cadence, 10 * duration),
        stats.norm(0, 1),
        stats.uniform(rv.min(), np.ptp(rv)),
        stats.norm(0, 1),
        stats.uniform(bis.min(), np.ptp(bis)),
        stats.norm(0, 1),
        stats.uniform(fwhm.min(), np.ptp(fwhm)),
        ModifiedLogUniform(0.1, 2 * np.ptp(rv)),
        ModifiedLogUniform(0.1, 2 * np.ptp(bis)),
        ModifiedLogUniform(0.1, 2 * np.ptp(fwhm)),
    ]
    return distributions
