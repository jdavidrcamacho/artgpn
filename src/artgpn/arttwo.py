"""Independent-output artificial Gaussian-process network."""

from copy import copy
from os import PathLike
from typing import Any, Optional, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.special import logsumexp
from scipy.stats import multivariate_normal, norm

from .node import Linear as NodeLinear
from .node import Polynomial as NodePolynomial
from .node import WhiteNoise as NodeWhiteNoise
from .weight import Linear as WeightLinear
from .weight import Polynomial as WeightPolynomial
from .weight import WhiteNoise as WeightWhiteNoise

_NON_STATIONARY = (NodeLinear, NodePolynomial, WeightLinear, WeightPolynomial)
_WHITE_NOISE = (NodeWhiteNoise, WeightWhiteNoise)
FloatArray = NDArray[np.float64]
FloatSequence = Sequence[float] | FloatArray


class Network:
    """Create a collection of GPs that share latent-node hyperparameters.

    Each output has its own weight kernel and is conditionally independent of
    the other outputs. A model with ``q`` nodes and ``p`` outputs therefore
    requires ``q * p`` weights, ordered by output and then node.
    """

    def __init__(self, num_nodes: int, time: ArrayLike, *args: ArrayLike):
        """Initialize a network from aligned observations.

        Parameters
        ----------
        num_nodes
            Number of shared node kernels in the model.
        time
            Non-empty one-dimensional observation coordinates.
        *args
            Alternating value and standard-uncertainty arrays. Every array
            must have the same length as ``time``.
        """
        if not isinstance(num_nodes, (int, np.integer)) or num_nodes <= 0:
            raise ValueError("num_nodes must be a positive integer")
        if not args or len(args) % 2:
            raise ValueError("args must contain value, uncertainty pairs")

        self.q = int(num_nodes)
        self.time = np.asarray(time, dtype=float)
        if self.time.ndim != 1 or self.time.size == 0:
            raise ValueError("time must be a non-empty one-dimensional array")
        if not np.all(np.isfinite(self.time)):
            raise ValueError("time must contain only finite values")
        self.p = len(args) // 2
        self.qp = self.q * self.p
        self.tt = np.tile(self.time, self.p)
        self.y = np.asarray(args[::2], dtype=float)
        self.yerr = np.asarray(args[1::2], dtype=float)
        if self.y.shape != (self.p, self.time.size):
            raise ValueError("every dataset must have the same length as time")
        if self.yerr.shape != self.y.shape:
            raise ValueError("each uncertainty array must match its dataset")
        if not np.all(np.isfinite(self.y)):
            raise ValueError("datasets must contain only finite values")
        if not np.all(np.isfinite(self.yerr)) or np.any(self.yerr < 0):
            raise ValueError(
                "measurement uncertainties must be finite and non-negative"
            )
        self.args = tuple(np.asarray(arg) for arg in args)
        self.means: np.ndarray = np.full(self.p, None, dtype=object)
        self._mean_pars: list[float] = []

    @staticmethod
    def _points(time: ArrayLike) -> FloatArray:
        """Validate a one-dimensional input grid."""
        points = np.asarray(time, dtype=float)
        if points.ndim != 1 or points.size == 0:
            raise ValueError("time must be a non-empty one-dimensional array")
        if not np.all(np.isfinite(points)):
            raise ValueError("time must contain only finite values")
        return points

    def _kernel_matrix(
        self, kernel: Any, time: Optional[ArrayLike] = None
    ) -> FloatArray:
        """Evaluate a kernel on a square input grid."""
        points = self.time if time is None else self._points(time)
        if isinstance(kernel, _NON_STATIONARY):
            return kernel(None, points[:, None], points[None, :])
        if isinstance(kernel, _WHITE_NOISE):
            return kernel.pars[0] ** 2 * np.eye(points.size)
        return kernel(points[:, None] - points[None, :])

    def _predict_kernel_matrix(
        self, kernel: Any, prediction_time: ArrayLike
    ) -> FloatArray:
        """Evaluate cross-covariance with the observation grid."""
        points = self._points(prediction_time)
        if isinstance(kernel, _NON_STATIONARY):
            return kernel(None, points[:, None], self.time[None, :])
        if isinstance(kernel, _WHITE_NOISE):
            return np.zeros((points.size, self.time.size))
        return kernel(points[:, None] - self.time[None, :])

    @staticmethod
    def _kernel_pars(kernel: Any) -> FloatArray:
        """Return a copy of a kernel's hyperparameters."""
        return np.asarray(kernel.pars, dtype=float).copy()

    @property
    def mean_pars_size(self) -> int:
        """Return the total number of configured mean parameters."""
        return sum(mean._parsize for mean in self.means if mean is not None)

    @property
    def mean_pars(self) -> list[float]:
        """Return the flattened mean parameters."""
        return self._mean_pars

    @mean_pars.setter
    def mean_pars(self, pars: Sequence[float]) -> None:
        """Update the flattened parameter vector of configured means."""
        values = list(pars)
        if len(values) != self.mean_pars_size:
            raise ValueError(f"expected {self.mean_pars_size} mean parameters")
        self._mean_pars = copy(values)
        for model in self.means:
            if model is not None:
                model.pars[:] = values[: model._parsize]
                del values[: model._parsize]

    def _validate_model(
        self,
        nodes: Sequence[Any],
        weights: Sequence[Any],
        means: Sequence[Any],
        jitters: FloatSequence,
    ) -> None:
        """Validate model component counts and jitter values."""
        if len(nodes) != self.q:
            raise ValueError(f"expected {self.q} nodes")
        if len(weights) != self.qp:
            raise ValueError(f"expected {self.qp} weights")
        if means is None or len(means) != self.p:
            raise ValueError(f"expected {self.p} means")
        if jitters is None or len(jitters) != self.p:
            raise ValueError(f"expected {self.p} jitters")
        jitter_values = np.asarray(jitters, dtype=float)
        if not np.all(np.isfinite(jitter_values)) or np.any(jitter_values < 0):
            raise ValueError("jitters must be finite and non-negative")

    def _mean(
        self, means: Sequence[Any], time: Optional[ArrayLike] = None
    ) -> FloatArray:
        """Evaluate and concatenate one mean function per output."""
        if means is None or len(means) != self.p:
            raise ValueError(f"expected {self.p} means")
        points = self.time if time is None else self._points(time)
        values = np.zeros((self.p, points.size), dtype=float)
        for index, mean_function in enumerate(means):
            if mean_function is not None:
                values[index] = mean_function(points)
        return values.ravel()

    def sample(self, kernel: ArrayLike, time: ArrayLike) -> FloatArray:
        """Draw a zero-mean sample from a covariance matrix."""
        points = self._points(time)
        covariance = np.asarray(kernel, dtype=float)
        if covariance.shape != (points.size, points.size):
            raise ValueError("kernel matrix shape must match time")
        return multivariate_normal(
            np.zeros(points.size), covariance, allow_singular=True
        ).rvs()

    def _output_covariance(
        self,
        nodes: Sequence[Any],
        weights: Sequence[Any],
        time: ArrayLike,
        output: int,
    ) -> FloatArray:
        """Build the latent covariance for a single output."""
        points = self._points(time)
        covariance = np.zeros((points.size, points.size))
        start = output * self.q
        for node_index, node_kernel in enumerate(nodes):
            weight_kernel = weights[start + node_index]
            covariance += self._kernel_matrix(
                weight_kernel, points
            ) * self._kernel_matrix(node_kernel, points)
        return covariance

    def _cross_covariance(
        self,
        nodes: Sequence[Any],
        weights: Sequence[Any],
        time: ArrayLike,
        output: int,
    ) -> FloatArray:
        """Build prediction-to-observation covariance for one output."""
        points = self._points(time)
        covariance = np.zeros((points.size, self.time.size))
        start = output * self.q
        for node_index, node_kernel in enumerate(nodes):
            weight_kernel = weights[start + node_index]
            covariance += self._predict_kernel_matrix(
                weight_kernel, points
            ) * self._predict_kernel_matrix(node_kernel, points)
        return covariance

    def _covariance_matrix(
        self,
        nodes: Sequence[Any],
        weights: Sequence[Any],
        time: ArrayLike,
        position_p: int,
        add_errors: bool = False,
    ) -> FloatArray:
        """Return one diagonal output block, using a one-based output index."""
        if not 1 <= position_p <= self.p:
            raise ValueError(f"dataset must be between 1 and {self.p}")
        covariance = self._output_covariance(
            nodes, weights, time, position_p - 1
        )
        if add_errors:
            if np.asarray(time).shape != self.time.shape:
                raise ValueError(
                    "measurement errors only exist at training times"
                )
            covariance += np.diag(self.yerr[position_p - 1] ** 2)
        return covariance

    def compute_matrix(
        self,
        nodes: Sequence[Any],
        weights: Sequence[Any],
        time: ArrayLike,
        nugget: bool = False,
        shift: bool = False,
    ) -> FloatArray:
        """Build the block-diagonal observed covariance matrix.

        Measurement variances are always included. ``nugget`` and ``shift``
        are retained as compatibility options; either adds 0.01 to the
        diagonal to stabilize a nearly singular covariance.
        """
        points = self._points(time)
        if points.shape != self.time.shape:
            raise ValueError("time must match the observation grid")
        if len(nodes) != self.q or len(weights) != self.qp:
            raise ValueError("node or weight count does not match the network")
        size = points.size * self.p
        covariance = np.zeros((size, size))
        for output in range(self.p):
            block = self._output_covariance(nodes, weights, points, output)
            block += np.diag(self.yerr[output] ** 2)
            start = output * points.size
            covariance[
                start : start + points.size, start : start + points.size
            ] = block
        if nugget:
            covariance += 0.01 * np.eye(size)
        if shift:
            covariance += 0.01 * np.eye(size)
        return covariance

    def log_likelihood(
        self,
        nodes: Sequence[Any],
        weights: Sequence[Any],
        means: Sequence[Any],
        jitters: FloatSequence,
    ) -> float:
        """Compute the sum of independent-output GP log likelihoods.

        Invalid or non-positive-definite covariance matrices return negative
        infinity, which is convenient for optimization and sampling.
        """
        self._validate_model(nodes, weights, means, jitters)
        self.means = np.asarray(means, dtype=object)
        residuals = self.y - self._mean(means).reshape(self.p, -1)
        log_likelihood = 0.0
        for output in range(self.p):
            covariance = self._output_covariance(
                nodes, weights, self.time, output
            )
            covariance += np.diag(
                self.yerr[output] ** 2 + float(jitters[output]) ** 2
            )
            if not np.all(np.isfinite(covariance)) or not np.all(
                np.isfinite(residuals[output])
            ):
                return float("-inf")
            try:
                factor = cho_factor(
                    covariance, lower=False, check_finite=False
                )
                solved = cho_solve(
                    factor, residuals[output], check_finite=False
                )
                log_likelihood += (
                    -0.5 * np.dot(residuals[output], solved)
                    - np.sum(np.log(np.diag(factor[0])))
                    - 0.5 * self.time.size * np.log(2 * np.pi)
                )
            except LinAlgError:
                return float("-inf")
        return float(log_likelihood)

    def marginalLikelihood_2ys(
        self,
        nodes: Sequence[Any],
        weights: Sequence[Any],
        means: Sequence[Any],
        jitters: FloatSequence,
        N: int = 1000,
        file: str | PathLike[str] = "saved_results.txt",
    ) -> float:
        """Estimate the two-output marginal likelihood by stable Monte Carlo."""
        if self.p != 2:
            raise ValueError("this estimator requires exactly two outputs")
        if N <= 0:
            raise ValueError("N must be positive")
        self._validate_model(nodes, weights, means, jitters)
        mean_values = self._mean(means).reshape(2, -1)
        errors = np.sqrt(
            self.yerr**2 + np.asarray(jitters, dtype=float)[:, None] ** 2
        )
        covariances = [
            self._output_covariance(nodes, weights, self.time, output)
            for output in range(2)
        ]
        sample_log_likelihoods = []
        with open(file, "a", encoding="utf-8") as stream:
            for index in range(N):
                total = 0.0
                for output in range(2):
                    sample = self.sample(covariances[output], self.time)
                    sample += mean_values[output]
                    total += np.sum(
                        norm(loc=sample, scale=errors[output]).logpdf(
                            self.y[output]
                        )
                    )
                sample_log_likelihoods.append(total)
                if (index + 1) % 500 == 0:
                    estimate = logsumexp(sample_log_likelihoods) - np.log(
                        index + 1
                    )
                    print(index + 1, estimate, file=stream)
        return float(logsumexp(sample_log_likelihoods) - np.log(N))

    def prediction(
        self,
        nodes: Sequence[Any],
        weights: Sequence[Any],
        means: Sequence[Any],
        jitters: FloatSequence,
        time: Optional[ArrayLike] = None,
        dataset: int = 1,
        include_noise: bool = False,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Predict one output's latent function at new coordinates.

        ``dataset`` uses the historical one-based numbering. The returned
        tuple contains posterior mean, posterior standard deviation, and the
        coordinates used for prediction. Jitter variance is excluded unless
        ``include_noise`` is true.
        """
        self._validate_model(nodes, weights, means, jitters)
        if not 1 <= dataset <= self.p:
            raise ValueError(f"dataset must be between 1 and {self.p}")
        points = self.time if time is None else self._points(time)
        output = dataset - 1
        residual = (
            self.y[output] - self._mean(means).reshape(self.p, -1)[output]
        )
        covariance = self._output_covariance(nodes, weights, self.time, output)
        covariance += np.diag(
            self.yerr[output] ** 2 + float(jitters[output]) ** 2
        )
        factor = cho_factor(covariance, check_finite=False)
        cross_covariance = self._cross_covariance(
            nodes, weights, points, output
        )
        prior_covariance = self._output_covariance(
            nodes, weights, points, output
        )
        predicted_mean = cross_covariance @ cho_solve(factor, residual)
        predicted_mean += self._mean(means, points).reshape(self.p, -1)[output]
        predicted_covariance = prior_covariance - cross_covariance @ cho_solve(
            factor, cross_covariance.T
        )
        predicted_covariance = 0.5 * (
            predicted_covariance + predicted_covariance.T
        )
        if include_noise:
            predicted_covariance += float(jitters[output]) ** 2 * np.eye(
                points.size
            )
        predicted_variance = np.clip(np.diag(predicted_covariance), 0.0, None)
        return predicted_mean, np.sqrt(predicted_variance), points


network = Network
