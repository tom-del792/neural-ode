# hybridode

Hybrid neural-network ODE models for PK/PD in JAX, work package 2 of the
M.Sc. thesis "Hybrid neural-network ODE models for PK/PD". Neural networks
replace poorly known terms of a mechanistic ODE model which
[`sbml2jax`](../sbml2jax) generates from SBML. The plan is described in the
[documentation](../docs/content/hybrid/index.md).

Everything specific to a substance (SBML model, inputs, outputs, dosing,
covariates) is configuration, so the same code applies to another model
without changes.

## Installation

```bash
cd hybridode
uv sync --extra dev
uv run pytest
```

## Warm-up: a plain network on a simulated panel

```bash
uv run hybridode train configs/data/warmup_apixaban.toml configs/networks/mlp.toml
```

simulates a panel of virtual patients with the apixaban model, trains a network
on it and evaluates it on patients which were held out, see the
[documentation](../docs/content/hybrid/warmup.md). A run is a data file of
`configs/data/` and a network file of `configs/networks/`. Generated files (datasets, weights, logs, figures) are not part of
the repository: they are written below `HYBRIDODE_RUNS` (default
`~/.cache/hybridodeode/runs`). `notebooks/walkthrough_warmup.ipynb` follows a run
(by default `warmup_absorption` with `mlp_small`) through every step, with the
code and the result of each.

```
configs/         data/: what is simulated and measured; networks/: the network and its training
notebooks/       walkthrough_warmup.ipynb: the warm-up step by step
examples/        scripts which regenerate the figures of the documentation
src/hybridode/
  config.py      reads and checks a case
  data/          population, simulation of the panel, noise, split, files
  nn/            the network of the warm-up (generic parts: ../mlcore)
  evaluation/    metrics and figures
  variants/      the hybrid models (next steps)
  runs.py        where generated files go, and what produced them
  warmup.py      the warm-up: generate, train, evaluate
  cli.py         the command `hybridode`
```

## License

MIT, see [LICENSE](LICENSE).
