"""Tests for reusable logic and naming in the long examples."""

import importlib
import pickle

import numpy as np
import pytest

from examples.Sun.workflow import (
    CHAIN_PATH,
    PARAMETER_LABELS,
    PLOT_PATHS,
    SUMMARY_PATH,
    credible_intervals,
    default_priors,
    draw_from_prior,
    log_prior,
    model_components,
)


def test_solar_artifact_names_are_descriptive():
    """Generated artifacts use stable snake-case names in one directory."""
    paths = (*PLOT_PATHS.values(), CHAIN_PATH, SUMMARY_PATH)
    assert len(paths) == len(set(paths))
    for path in paths:
        assert path.parent.name == "output"
        assert path.name.startswith("sun_activity_")
        assert not any(character.isupper() for character in path.name)


def test_solar_prior_draw_obeys_conditional_constraint():
    """Prior draws and densities agree on the decay/period constraint."""
    priors = default_priors()
    draw = draw_from_prior(priors, np.random.default_rng(42))
    assert draw.shape == (len(PARAMETER_LABELS),)
    assert draw[0] >= 0.5 * draw[1]
    assert np.isfinite(log_prior(draw, priors))
    invalid = draw.copy()
    invalid[0] = 0.49 * invalid[1]
    assert log_prior(invalid, priors) == -np.inf


def test_solar_model_parameter_mapping():
    """The shared workflow maps all 15 values to the intended components."""
    parameters = np.arange(1, 16, dtype=float)
    nodes, weights, means, jitters = model_components(parameters)
    assert np.array_equal(nodes[0].pars, parameters[:3])
    assert [kernel.c for kernel in weights] == [4, 5, 6]
    assert [model.pars for model in means] == [[7, 8], [9, 10], [11, 12]]
    assert jitters == [13, 14, 15]


def test_credible_intervals_shape_and_validation():
    """Posterior summaries use median, upper error, and lower error columns."""
    samples = np.arange(20, dtype=float).reshape(10, 2)
    intervals = credible_intervals(samples)
    assert intervals.shape == (2, 3)
    assert np.all(intervals[:, 1:] >= 0)
    with pytest.raises(ValueError):
        credible_intervals(np.array([]))


@pytest.mark.parametrize(
    "module_name",
    (
        "examples.Sun.sample_solar_activity",
        "examples.Sun.summarize_solar_activity",
    ),
)
def test_solar_scripts_are_safe_to_import(module_name):
    """Importing an example must not start sampling or require chain files."""
    importlib.import_module(module_name)


def test_log_probability_and_hdf_backend_support_multiprocessing(tmp_path):
    """The posterior is pickle-safe and the declared HDF backend is usable."""
    module = importlib.import_module("examples.Sun.sample_solar_activity")
    time = np.arange(3, dtype=float)
    process = module.Network(1, time, time, np.ones(3))
    evaluator = module.LogProbability(process, default_priors())
    assert pickle.loads(pickle.dumps(evaluator)).process.p == 1
    backend = module.emcee.backends.HDFBackend(tmp_path / "chain.h5")
    backend.reset(4, 2)
    assert backend.shape == (4, 2)
