"""Deterministic mean functions for artgpn models."""

from functools import wraps
from typing import Any, Callable, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
MeanCallable = Callable[[Any, FloatArray], FloatArray]

__all__ = [
    "Constant",
    "Linear",
    "Parabola",
    "Cubic",
    "Sine",
    "Cosine",
    "Keplerian",
]


def array_input(
    function: MeanCallable,
) -> Callable[[Any, ArrayLike], FloatArray]:
    """Convert a mean model's input to a one-dimensional NumPy array."""

    @wraps(function)
    def wrapped(self: Any, time: ArrayLike) -> FloatArray:
        """Evaluate after normalizing the input representation."""
        points = np.atleast_1d(np.asarray(time, dtype=float))
        return function(self, points)

    return wrapped


class MeanModel(object):
    """Base class for deterministic GP mean functions."""

    _parsize = 0

    def __init__(self, *pars: float) -> None:
        self.pars = list(pars)

    def __repr__(self) -> str:
        """Representation of each instance"""
        return "{0}({1})".format(
            self.__class__.__name__, ", ".join(map(str, self.pars))
        )

    def __call__(self, t: ArrayLike) -> FloatArray:
        """Evaluate the mean function at the supplied coordinates."""
        raise NotImplementedError

    @classmethod
    def initialize(cls) -> Self:
        """Initialize instance, setting all parameters to 0."""
        return cls(*([0.0] * cls._parsize))

    def __add__(self, other: "MeanModel") -> "Sum":
        return Sum(self, other)

    def __radd__(self, other: "MeanModel") -> "Sum":
        return self.__add__(other)


class Sum(MeanModel):
    """
    Sum of two mean functions
    """

    def __init__(self, m1: MeanModel, m2: MeanModel) -> None:
        self.m1, self.m2 = m1, m2

    @property
    def _parsize(self) -> int:  # type: ignore[override]
        """Return the combined parameter count."""
        return self.m1._parsize + self.m2._parsize

    @property
    def pars(self) -> list[float]:  # type: ignore[override]
        """Return the concatenated component parameters."""
        return self.m1.pars + self.m2.pars

    def __repr__(self) -> str:
        return "{0} + {1}".format(self.m1, self.m2)

    @array_input
    def __call__(self, t: FloatArray) -> FloatArray:
        return self.m1(t) + self.m2(t)


class Constant(MeanModel):
    """
    A constant offset mean function
    """

    _parsize = 1

    def __init__(self, c: float) -> None:
        super(Constant, self).__init__(c)

    @array_input
    def __call__(self, t: FloatArray) -> FloatArray:
        return np.full(t.shape, self.pars[0])


class Linear(MeanModel):
    """
    A linear mean function
    m(t) = slope * t + intercept
    """

    _parsize = 2

    def __init__(self, slope: float, intercept: float) -> None:
        super(Linear, self).__init__(slope, intercept)

    @array_input
    def __call__(self, t: FloatArray) -> FloatArray:
        return self.pars[0] * t + self.pars[1]


class Parabola(MeanModel):
    """
    A 2nd degree polynomial mean function
    m(t) = quad * t**2 + slope * t + intercept
    """

    _parsize = 3

    def __init__(self, quad: float, slope: float, intercept: float) -> None:
        super(Parabola, self).__init__(quad, slope, intercept)

    @array_input
    def __call__(self, t: FloatArray) -> FloatArray:
        return np.asarray(np.polyval(self.pars, t), dtype=float)


class Cubic(MeanModel):
    """
    A 3rd degree polynomial mean function
    m(t) = cub * t**3 + quad * t**2 + slope * t + intercept
    """

    _parsize = 4

    def __init__(
        self, cub: float, quad: float, slope: float, intercept: float
    ) -> None:
        super(Cubic, self).__init__(cub, quad, slope, intercept)

    @array_input
    def __call__(self, t: FloatArray) -> FloatArray:
        return np.asarray(np.polyval(self.pars, t), dtype=float)


class Sine(MeanModel):
    """
    A sinusoidal mean function
    m(t) = amplitude * sine((2*pi*t/P) + phase) + displacement
    """

    _parsize = 4

    def __init__(self, amp: float, P: float, phi: float, D: float) -> None:
        super(Sine, self).__init__(amp, P, phi, D)

    @array_input
    def __call__(self, t: FloatArray) -> FloatArray:
        return (
            self.pars[0]
            * np.sin((2 * np.pi * t / self.pars[1]) + self.pars[2])
            + self.pars[3]
        )


class Cosine(MeanModel):
    """
    Another sinusoidal mean function
    m(t) = amplitude * cosine((2*pi*t/P) + phase) + displacement
    """

    _parsize = 4

    def __init__(self, amp: float, P: float, phi: float, D: float) -> None:
        super(Cosine, self).__init__(amp, P, phi, D)

    @array_input
    def __call__(self, t: FloatArray) -> FloatArray:
        return (
            self.pars[0]
            * np.cos((2 * np.pi * t / self.pars[1]) + self.pars[2])
            + self.pars[3]
        )


class Keplerian(MeanModel):
    """
    Keplerian function with phi
    tan[phi(t) / 2 ] = sqrt(1+e / 1-e) * tan[E(t) / 2] = true anomaly
    E(t) - e*sin[E(t)] = M(t) = eccentric anomaly
    M(t) = (2*pi*t/tau) + M0 = Mean anomaly
    P  = period in days
    e = eccentricity
    K = RV amplitude in m/s
    w = longitude of the periastron
    phi = orbital phase

    RV = K[cos(w+v) + e*cos(w)]
    """

    _parsize = 5

    def __init__(
        self, P: float, K: float, e: float, w: float, phi: float
    ) -> None:
        super(Keplerian, self).__init__(P, K, e, w, phi)

    @array_input
    def __call__(self, t: FloatArray) -> FloatArray:
        P, K, e, w, phi = self.pars
        from .utils import _keplerian_rv

        return _keplerian_rv(t, P, K, e, w, phi, 0.0)


##### END
