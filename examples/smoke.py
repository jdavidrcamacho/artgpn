"""Small, non-interactive end-to-end artgpn example."""

import numpy as np

from artgpn import Network, mean, node, weight


def main() -> None:
    """Fit and predict a deterministic synthetic data set."""
    time = np.linspace(0, 8, 24)
    errors = np.full_like(time, 0.08)
    values = np.sin(2 * np.pi * time / 2.5)

    model = Network(1, time, values, errors)
    nodes = [node.Periodic(2.5, 0.7)]
    weights = [weight.SquaredExponential(1.0, 4.0)]
    means = [mean.Constant(0.0)]
    jitters = [0.02]

    likelihood = model.log_likelihood(nodes, weights, means, jitters)
    prediction, uncertainty, prediction_time = model.prediction(
        nodes, weights, means, jitters, dataset=1
    )

    assert np.isfinite(likelihood)
    assert prediction.shape == uncertainty.shape == prediction_time.shape
    assert np.all(np.isfinite(prediction))
    assert np.all(uncertainty >= 0)
    print(f"artgpn smoke example passed (log likelihood: {likelihood:.3f})")


if __name__ == "__main__":
    main()
