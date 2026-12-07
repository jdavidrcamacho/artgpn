# Examples

Install the example dependencies first:

```bash
poetry install --all-extras
```

## Lightweight smoke example

```bash
make run-examples
```

This executes the smoke check and the CoRoT-7 plotting example without running
the long solar sampler. Both are also exercised by the repository checks.

## CoRoT-7 multi-output fit

```bash
poetry run python examples/CoRoT-7/corot7_multi_output.py
```

The script prints the log likelihood and writes the clearly named figure
`examples/CoRoT-7/output/corot7_multi_output_fit.png`.

## Solar activity inference

The solar workflow is intentionally long-running. First sample the posterior:

```bash
poetry run python examples/Sun/sample_solar_activity.py
```

Useful controls include `--iterations`, `--processes`, `--check-interval`, and
`--seed`. The chain is stored as
`examples/Sun/output/sun_activity_chain.h5`. Then generate the summaries:

```bash
poetry run python examples/Sun/summarize_solar_activity.py
```

All generated artifacts live under `examples/Sun/output/` and use descriptive
names such as `sun_activity_posterior_corner.png`,
`sun_activity_map_fit.png`, and `sun_activity_rv_residuals.png`. The output
directory is ignored by Git.

The PNG files alongside the scripts and ending in `_reference.png` are the
historical reference results. Their names now describe their contents rather
than relying on an unexplained numeric sequence.
