"""Legacy configured interface for the artificial GP network."""

from typing import Any, Optional, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .arttwo import Network as BaseNetwork

FloatArray = NDArray[np.float64]


class network(BaseNetwork):
    """Backward-compatible network that stores its model components.

    New code should generally use :class:`artgpn.arttwo.Network`, which takes
    explicit weight kernels rather than a template and separate amplitudes.
    """

    def __init__(
        self,
        nodes: Sequence[Any],
        weights: Any,
        weights_values: Sequence[float],
        means: Sequence[Any],
        jitters: ArrayLike,
        time: ArrayLike,
        *args: ArrayLike,
    ) -> None:
        """Initialize the configured legacy interface."""
        super().__init__(len(nodes), time, *args)
        self.nodes = np.asarray(nodes, dtype=object)
        self.weights = np.asarray(weights, dtype=object)
        self.weights_values = np.asarray(weights_values, dtype=float)
        self.means = np.asarray(means, dtype=object)
        self.jitters = np.asarray(jitters, dtype=float)
        if self.weights.size == 0:
            raise ValueError("at least one weight template is required")
        if self.weights_values.shape != (self.qp,):
            raise ValueError(f"expected {self.qp} weight amplitudes")
        if self.means.shape != (self.p,):
            raise ValueError(f"expected {self.p} means")
        if self.jitters.shape != (self.p,):
            raise ValueError(f"expected {self.p} jitters")

    def _expanded_weights(self, weight: Any, values: ArrayLike) -> list[Any]:
        """Build one weight per node/output from the legacy template."""
        template = (
            weight[0]
            if isinstance(weight, (list, tuple, np.ndarray))
            else weight
        )
        amplitudes = np.asarray(values, dtype=float)
        if amplitudes.shape != (self.qp,):
            raise ValueError(f"expected {self.qp} weight amplitudes")
        expanded = []
        for amplitude in amplitudes:
            parameters = self._kernel_pars(template)
            parameters[0] = amplitude
            expanded.append(type(template)(*parameters))
        return expanded

    def _covariance_matrix(  # type: ignore[override]
        self,
        nodes: Sequence[Any],
        weight: Any,
        weight_values: Sequence[float],
        time: ArrayLike,
        position_p: int,
        add_errors: bool = False,
    ) -> FloatArray:
        """Return a legacy-interface output covariance block."""
        expanded = self._expanded_weights(weight, weight_values)
        return super()._covariance_matrix(
            nodes, expanded, time, position_p, add_errors
        )

    def compute_matrix(  # type: ignore[override]
        self,
        nodes: Sequence[Any],
        weight: Any,
        weight_values: Sequence[float],
        time: ArrayLike,
        nugget: bool = False,
        shift: bool = False,
    ) -> FloatArray:
        """Build the full legacy-interface covariance matrix."""
        expanded = self._expanded_weights(weight, weight_values)
        return super().compute_matrix(nodes, expanded, time, nugget, shift)

    def log_likelihood(  # type: ignore[override]
        self,
        nodes: Sequence[Any],
        weights: Any,
        weights_values: Sequence[float],
        means: Sequence[Any],
        jitters: ArrayLike,
    ) -> float:
        """Compute the configured network log likelihood."""
        expanded = self._expanded_weights(weights, weights_values)
        return super().log_likelihood(
            nodes, expanded, means, np.asarray(jitters, dtype=float)
        )

    def prediction(  # type: ignore[override]
        self,
        nodes: Optional[Sequence[Any]] = None,
        weights: Any = None,
        weights_values: Optional[Sequence[float]] = None,
        means: Optional[Sequence[Any]] = None,
        jitters: Optional[ArrayLike] = None,
        time: Optional[ArrayLike] = None,
        dataset: int = 1,
        include_noise: bool = False,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Predict through the configured legacy interface."""
        selected_nodes = self.nodes if nodes is None else nodes
        selected_weights = self.weights if weights is None else weights
        selected_values = (
            self.weights_values if weights_values is None else weights_values
        )
        selected_means = self.means if means is None else means
        selected_jitters = self.jitters if jitters is None else jitters
        expanded = self._expanded_weights(
            selected_weights, np.asarray(selected_values, dtype=float)
        )
        return super().prediction(
            list(selected_nodes),
            expanded,
            list(selected_means),
            np.asarray(selected_jitters, dtype=float),
            time,
            dataset,
            include_noise,
        )


Network = network
