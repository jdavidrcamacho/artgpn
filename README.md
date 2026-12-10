# artgpn

[![GitHub Actions](https://github.com/jdavidrcamacho/artgpn/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/jdavidrcamacho/artgpn/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

`artgpn` fits several time series with Gaussian processes whose covariance
functions share latent *node* hyperparameters while retaining an independent
*weight* kernel for every node/output pair. It was developed for jointly
analysing astronomical radial velocities and activity indicators, but the
implementation is general-purpose.

---
## Model

For output *d*, the package uses

```math
K_d(t,t') = \sum_{q=1}^{Q} k^{(w)}_{dq}(t,t') k^{(f)}_q(t,t'),
```

with measurement variance and an optional jitter variance added to the
diagonal. Products and sums of positive-semidefinite kernels remain
positive-semidefinite, so this is a valid Gaussian-process covariance.

The outputs share node hyperparameters, but their likelihoods are
conditionally independent. Consequently, this implementation does **not**
model the non-zero cross-output covariance of a full Gaussian Process
Regression Network (GPRN). This distinction matters if you need one observed
output to directly predict another.

---
## Installation

artgpn supports Python 3.11–3.14. Once the release is available on PyPI,
install it with:

```bash
python -m pip install artgpn
```

For the optional sampling or example dependencies, use
`python -m pip install "artgpn[sampling]"` or
`python -m pip install "artgpn[examples]"`.

To install from a checkout:

```bash
python -m pip install .
```

For sampling helpers and runnable examples:

```bash
python -m pip install ".[sampling]"
python -m pip install ".[examples]"
```

For development with Poetry:

```bash
poetry install --all-extras
make run-tests
```

---
## Quick start

```python
import numpy as np

from artgpn import Network, mean, node, weight

t = np.linspace(0, 10, 30)
y = np.sin(2 * np.pi * t / 3)
yerr = np.full_like(t, 0.1)

model = Network(1, t, y, yerr)
nodes = [node.Periodic(3.0, 0.8)]
weights = [weight.SquaredExponential(1.0, 5.0)]
means = [mean.Constant(0.0)]
jitters = [0.05]

log_likelihood = model.log_likelihood(nodes, weights, means, jitters)
prediction, uncertainty, prediction_time = model.prediction(
    nodes, weights, means, jitters, dataset=1
)
```

`dataset` is one-based. Supply one weight for every node/output pair, ordered
by output and then node. See [`examples/`](examples/) for a multi-output
CoRoT-7 walkthrough and a longer solar-data inference example.

---
## Development

```bash
make check-static
make run-tests
make run-examples
make check-package
# Or run everything:
make check-all
```

GitHub Actions runs formatting, linting, the supported Python test matrix, a
smoke example, and package build checks. Publishing runs when a GitHub release
is published.

---
## References

- J. D. R. Camacho, *Advanced statistical data analysis methods for the
  detection of other Earths*, University of Porto (2022),
  [thesis](https://repositorio-aberto.up.pt/handle/10216/141524).

---
## License

MIT. Copyright © 2018–2026 João Camacho.

---
## AI disclaimer

This project uses AI-assisted development tools. AI agents have operated
autonomously on multi-step tasks, while a human reviewed their output and
diffs, resolved conflicts, and approved merges. Final decisions and
responsibility remain with the human maintainers.

For a release predating AI-assisted development, use artgrn 1.0.0 or earlier.