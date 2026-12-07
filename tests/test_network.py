"""Tests for the artificial Gaussian-process network."""

import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.stats import multivariate_normal

from artgpn import mean, node, weight
from artgpn.art import network as LegacyNetwork
from artgpn.arttwo import Network, network


@pytest.fixture
def observations():
    """Return two small deterministic time series."""
    time = np.array([0.0, 0.5, 1.0])
    first = np.array([0.2, -0.1, 0.4])
    second = np.array([-0.3, 0.1, 0.2])
    first_error = np.array([0.1, 0.2, 0.15])
    second_error = np.array([0.2, 0.1, 0.25])
    return time, first, first_error, second, second_error


def test_lowercase_network_alias():
    """The historical lowercase class remains available."""
    assert network is Network


def test_constructor_validates_observations(observations):
    """Observation pairs cannot silently truncate or broadcast."""
    time, first, first_error, _, _ = observations
    with pytest.raises(ValueError):
        Network(0, time, first, first_error)
    with pytest.raises(ValueError):
        Network(1, time, first)
    with pytest.raises(ValueError):
        Network(1, time, first[:-1], first_error)
    with pytest.raises(ValueError):
        Network(1, time, first, -first_error)
    with pytest.raises(ValueError):
        Network(1, time, first, np.full_like(first_error, np.nan))


def test_kernel_matrix_accepts_none_and_zero_grid(observations):
    """A grid containing only zero is not confused with a missing grid."""
    time, first, first_error, _, _ = observations
    process = Network(1, time, first, first_error)
    kernel = node.SquaredExponential(1.0)
    assert process._kernel_matrix(kernel).shape == (3, 3)
    assert process._kernel_matrix(kernel, np.array([0.0])).shape == (1, 1)


def test_covariance_squares_measurement_errors(observations):
    """Measurement errors enter covariance as variances exactly once."""
    time, first, first_error, second, second_error = observations
    process = Network(1, time, first, first_error, second, second_error)
    nodes = [node.SquaredExponential(0.8)]
    weights = [weight.Constant(1.2), weight.Constant(0.7)]
    covariance = process.compute_matrix(nodes, weights, time)
    latent = nodes[0](time[:, None] - time[None, :])
    expected = block_diag(
        weights[0](time[:, None] - time[None, :]) * latent
        + np.diag(first_error**2),
        weights[1](time[:, None] - time[None, :]) * latent
        + np.diag(second_error**2),
    )
    assert np.allclose(covariance, expected)


def test_likelihood_matches_scipy(observations):
    """Independent-output likelihood agrees with SciPy's Gaussian density."""
    time, first, first_error, second, second_error = observations
    process = Network(1, time, first, first_error, second, second_error)
    nodes = [node.Matern32(0.8)]
    weights = [weight.Constant(1.2), weight.Constant(0.7)]
    means = [mean.Constant(0.1), mean.Constant(-0.2)]
    jitters = [0.05, 0.08]
    actual = process.log_likelihood(nodes, weights, means, jitters)
    expected = 0.0
    difference = time[:, None] - time[None, :]
    for values, errors, weight_kernel, model, jitter in zip(
        (first, second),
        (first_error, second_error),
        weights,
        means,
        jitters,
    ):
        covariance = weight_kernel(difference) * nodes[0](difference)
        covariance += np.diag(errors**2 + jitter**2)
        expected += multivariate_normal.logpdf(
            values, mean=model(time), cov=covariance
        )
    assert np.isclose(actual, expected)


def test_multi_node_weights_are_grouped_by_output(observations):
    """Multiple nodes use the documented output-major weight ordering."""
    time, first, first_error, second, second_error = observations
    process = Network(2, time, first, first_error, second, second_error)
    nodes = [node.Constant(1.0), node.Constant(1.0)]
    weights = [
        weight.Constant(1.0),
        weight.Constant(2.0),
        weight.Constant(3.0),
        weight.Constant(4.0),
    ]
    covariance = process.compute_matrix(nodes, weights, time)
    first_block = covariance[: time.size, : time.size]
    second_block = covariance[time.size :, time.size :]
    assert np.allclose(first_block - np.diag(first_error**2), 1**2 + 2**2)
    assert np.allclose(second_block - np.diag(second_error**2), 3**2 + 4**2)


def test_prediction_matches_gp_conditioning(observations):
    """Prediction uses the matrix Schur complement."""
    time, first, first_error, _, _ = observations
    process = Network(1, time, first, first_error)
    nodes = [node.SquaredExponential(0.8)]
    weights = [weight.Constant(1.2)]
    means = [mean.Constant(0.1)]
    jitters = [0.05]
    prediction_time = np.array([0.25, 0.75])
    predicted_mean, predicted_std, returned_time = process.prediction(
        nodes, weights, means, jitters, prediction_time
    )
    train_difference = time[:, None] - time[None, :]
    cross_difference = prediction_time[:, None] - time[None, :]
    prior_difference = prediction_time[:, None] - prediction_time[None, :]
    covariance = weights[0](train_difference) * nodes[0](train_difference)
    covariance += np.diag(first_error**2 + jitters[0] ** 2)
    cross = weights[0](cross_difference) * nodes[0](cross_difference)
    prior = weights[0](prior_difference) * nodes[0](prior_difference)
    expected_mean = mean.Constant(0.1)(prediction_time)
    expected_mean += cross @ np.linalg.solve(
        covariance, first - means[0](time)
    )
    expected_covariance = prior - cross @ np.linalg.solve(covariance, cross.T)
    assert np.allclose(predicted_mean, expected_mean)
    assert np.allclose(predicted_std**2, np.diag(expected_covariance))
    assert np.array_equal(returned_time, prediction_time)


def test_white_noise_is_not_cross_covariance(observations):
    """Independent noise is excluded from latent cross-covariance."""
    time, first, first_error, _, _ = observations
    process = Network(1, time, first, first_error)
    assert np.allclose(
        process._predict_kernel_matrix(node.WhiteNoise(1), time), 0
    )


def test_additive_nugget_does_not_shrink_covariance(observations):
    """A nugget adds diagonal variance without altering correlations."""
    time, first, first_error, _, _ = observations
    process = Network(1, time, first, first_error)
    nodes = [node.SquaredExponential(1)]
    weights = [weight.Constant(1)]
    plain = process.compute_matrix(nodes, weights, time)
    nugget = process.compute_matrix(nodes, weights, time, nugget=True)
    assert np.allclose(nugget - plain, 0.01 * np.eye(time.size))


def test_legacy_interface_matches_explicit_weights(observations):
    """The legacy amplitude interface produces the same likelihood."""
    time, first, first_error, second, second_error = observations
    nodes = [node.SquaredExponential(0.8)]
    template = [weight.Constant(1)]
    amplitudes = [1.2, 0.7]
    means = [mean.Constant(0.1), mean.Constant(-0.2)]
    jitters = [0.05, 0.08]
    legacy = LegacyNetwork(
        nodes,
        template,
        amplitudes,
        means,
        jitters,
        time,
        first,
        first_error,
        second,
        second_error,
    )
    explicit = Network(1, time, first, first_error, second, second_error)
    expected = explicit.log_likelihood(
        nodes,
        [weight.Constant(1.2), weight.Constant(0.7)],
        means,
        jitters,
    )
    assert np.isclose(
        legacy.log_likelihood(nodes, template, amplitudes, means, jitters),
        expected,
    )
