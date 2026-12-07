"""Mathematical regression tests for node and weight kernels."""

import numpy as np
import pytest

from artgpn import node, weight


@pytest.mark.parametrize(
    "kernel",
    [
        node.Constant(1.2),
        node.WhiteNoise(0.2),
        node.SquaredExponential(0.7),
        node.Periodic(2.0, 0.8),
        node.QuasiPeriodic(3.0, 2.0, 0.8),
        node.RationalQuadratic(1.5, 0.7),
        node.RQP(1.5, 3.0, 2.0, 0.8),
        node.Cosine(2.0),
        node.Exponential(0.7),
        node.Matern32(0.7),
        node.Matern52(0.7),
        node.GammaExp(1.2, 0.7),
    ],
)
def test_stationary_node_kernel_is_symmetric_psd(kernel):
    """Every documented node kernel must be a valid covariance matrix."""
    time = np.linspace(0, 2, 8)
    matrix = kernel(time[:, None] - time[None, :])
    assert np.allclose(matrix, matrix.T)
    assert np.all(np.isfinite(matrix))
    assert np.min(np.linalg.eigvalsh(matrix)) > -1e-10


@pytest.mark.parametrize(
    "kernel",
    [
        weight.Constant(1.2),
        weight.WhiteNoise(0.2),
        weight.SquaredExponential(1.2, 0.7),
        weight.Periodic(1.2, 2.0, 0.8),
        weight.QuasiPeriodic(1.2, 3.0, 2.0, 0.8),
        weight.RationalQuadratic(1.2, 1.5, 0.7),
        weight.RQP(1.2, 1.5, 3.0, 2.0, 0.8),
        weight.Cosine(1.2, 2.0),
        weight.Laplacian(1.2, 0.7),
        weight.Exponential(1.2, 0.7),
        weight.Matern32(1.2, 0.7),
        weight.Matern52(1.2, 0.7),
        weight.GammaExp(1.2, 1.2, 0.7),
    ],
)
def test_stationary_weight_kernel_is_symmetric_psd(kernel):
    """Every documented stationary weight is a valid covariance matrix."""
    time = np.linspace(0, 2, 8)
    matrix = kernel(time[:, None] - time[None, :])
    assert np.allclose(matrix, matrix.T)
    assert np.all(np.isfinite(matrix))
    assert np.min(np.linalg.eigvalsh(matrix)) > -1e-10


@pytest.mark.parametrize(
    "kernel",
    [
        node.Linear(0.3),
        node.Polynomial(0.7, 2.0, 2),
        weight.Linear(1.2, 0.3),
        weight.Polynomial(1.2, 0.7, 2.0, 2),
    ],
)
def test_nonstationary_kernel_is_symmetric_psd(kernel):
    """Linear and polynomial covariance matrices are positive semidefinite."""
    time = np.linspace(0, 2, 8)
    matrix = kernel(None, time[:, None], time[None, :])
    assert np.allclose(matrix, matrix.T)
    assert np.min(np.linalg.eigvalsh(matrix)) > -1e-10


def test_matern52_matches_closed_form():
    """Matérn-5/2 follows the standard closed-form parameterization."""
    distance = np.array([0.0, 0.5, 1.0])
    length_scale = 0.7
    scaled = np.sqrt(5) * distance / length_scale
    expected = (1 + scaled + scaled**2 / 3) * np.exp(-scaled)
    assert np.allclose(node.Matern52(length_scale)(distance), expected)
    assert np.allclose(
        weight.Matern52(2, length_scale)(distance), 4 * expected
    )


def _finite_log_derivative(
    kernel_type, parameters, index, r, t1=None, t2=None
):
    epsilon = 1e-6
    plus = np.asarray(parameters, dtype=float).copy()
    minus = plus.copy()
    plus[index] *= np.exp(epsilon)
    minus[index] *= np.exp(-epsilon)
    if t1 is None:
        upper = kernel_type(*plus)(r)
        lower = kernel_type(*minus)(r)
    else:
        upper = kernel_type(*plus)(r, t1, t2)
        lower = kernel_type(*minus)(r, t1, t2)
    return (upper - lower) / (2 * epsilon)


@pytest.mark.parametrize(
    "kernel_type,derivative_type,parameters,index",
    [
        (weight.Constant, weight.dConstant_dc, [1.2], 0),
        (
            weight.SquaredExponential,
            weight.dSquaredExponential_dweight,
            [1.2, 0.7],
            0,
        ),
        (
            weight.SquaredExponential,
            weight.dSquaredExponential_dell,
            [1.2, 0.7],
            1,
        ),
        (weight.Periodic, weight.dPeriodic_dweight, [1.2, 2.1, 0.7], 0),
        (weight.Periodic, weight.dPeriodic_dP, [1.2, 2.1, 0.7], 1),
        (weight.Periodic, weight.dPeriodic_dell, [1.2, 2.1, 0.7], 2),
        (
            weight.QuasiPeriodic,
            weight.dQuasiPeriodic_dweight,
            [1.2, 3, 2.1, 0.7],
            0,
        ),
        (
            weight.QuasiPeriodic,
            weight.dQuasiPeriodic_delle,
            [1.2, 3, 2.1, 0.7],
            1,
        ),
        (
            weight.QuasiPeriodic,
            weight.dQuasiPeriodic_dP,
            [1.2, 3, 2.1, 0.7],
            2,
        ),
        (
            weight.QuasiPeriodic,
            weight.dQuasiPeriodic_dellp,
            [1.2, 3, 2.1, 0.7],
            3,
        ),
        (
            weight.RationalQuadratic,
            weight.dRationalQuadratic_dweight,
            [1.2, 1.5, 0.7],
            0,
        ),
        (
            weight.RationalQuadratic,
            weight.dRationalQuadratic_dalpha,
            [1.2, 1.5, 0.7],
            1,
        ),
        (
            weight.RationalQuadratic,
            weight.dRationalQuadratic_dell,
            [1.2, 1.5, 0.7],
            2,
        ),
        (weight.RQP, weight.dRQP_dweight, [1.2, 1.5, 3, 2.1, 0.7], 0),
        (weight.RQP, weight.dRQP_dalpha, [1.2, 1.5, 3, 2.1, 0.7], 1),
        (weight.RQP, weight.dRQP_delle, [1.2, 1.5, 3, 2.1, 0.7], 2),
        (weight.RQP, weight.dRQP_dP, [1.2, 1.5, 3, 2.1, 0.7], 3),
        (weight.RQP, weight.dRQP_dellp, [1.2, 1.5, 3, 2.1, 0.7], 4),
        (weight.Cosine, weight.dCosine_dweight, [1.2, 2.1], 0),
        (weight.Cosine, weight.dCosine_dP, [1.2, 2.1], 1),
        (weight.Exponential, weight.dExponential_dweight, [1.2, 0.7], 0),
        (weight.Exponential, weight.dExponential_dell, [1.2, 0.7], 1),
        (weight.Laplacian, weight.dLaplacian_dweight, [1.2, 0.7], 0),
        (weight.Laplacian, weight.dLaplacian_dell, [1.2, 0.7], 1),
        (weight.Matern32, weight.dMatern32_dweight, [1.2, 0.7], 0),
        (weight.Matern32, weight.dMatern32_dell, [1.2, 0.7], 1),
        (weight.Matern52, weight.dMatern52_dweight, [1.2, 0.7], 0),
        (weight.Matern52, weight.dMatern52_dell, [1.2, 0.7], 1),
        (weight.GammaExp, weight.dGammaExp_dweight, [1.2, 1.3, 0.7], 0),
        (weight.GammaExp, weight.dGammaExp_dgamma, [1.2, 1.3, 0.7], 1),
        (weight.GammaExp, weight.dGammaExp_dell, [1.2, 1.3, 0.7], 2),
    ],
)
def test_stationary_log_derivative(
    kernel_type, derivative_type, parameters, index
):
    """Analytic log-parameter derivatives agree with finite differences."""
    r = np.array([[-1.0, -0.4, 0.0, 0.4, 1.0]])
    expected = _finite_log_derivative(kernel_type, parameters, index, r)
    actual = derivative_type(*parameters)(r)
    assert np.allclose(actual, expected, rtol=2e-5, atol=2e-7)


@pytest.mark.parametrize(
    "kernel_type,derivative_type,parameters,index",
    [
        (weight.Linear, weight.dLinear_dweight, [1.2, 0.3], 0),
        (weight.Linear, weight.dLinear_dc, [1.2, 0.3], 1),
        (
            weight.Polynomial,
            weight.dPolynomial_dweight,
            [1.2, 0.7, 2.0, 2.0],
            0,
        ),
        (weight.Polynomial, weight.dPolynomial_da, [1.2, 0.7, 2.0, 2.0], 1),
        (weight.Polynomial, weight.dPolynomial_db, [1.2, 0.7, 2.0, 2.0], 2),
        (weight.Polynomial, weight.dPolynomial_dc, [1.2, 0.7, 2.0, 2.0], 3),
    ],
)
def test_nonstationary_log_derivative(
    kernel_type, derivative_type, parameters, index
):
    """Non-stationary analytic derivatives agree with finite differences."""
    t1 = np.array([[0.2], [0.8]])
    t2 = np.array([[0.1, 0.6]])
    r = t1 - t2
    expected = _finite_log_derivative(
        kernel_type, parameters, index, r, t1, t2
    )
    actual = derivative_type(*parameters)(r, t1, t2)
    assert np.allclose(actual, expected, rtol=2e-5, atol=2e-7)


def test_white_noise_log_derivative_preserves_rectangular_shape():
    """The white-noise derivative supports rectangular cross matrices."""
    difference = np.zeros((2, 3))
    derivative = weight.dWhiteNoise_dwn(1.2)(difference)
    assert derivative.shape == difference.shape
    assert np.allclose(derivative, 2 * 1.2**2 * np.eye(2, 3))
