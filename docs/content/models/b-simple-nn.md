# B, SimpleNN-Proxy, pointwise: a plain network

The first step of work package 2 has no hybrid model yet. A neural network learns the pharmacokinetics and pharmacodynamics of simulated patients, which the mechanistic model simulates. It sets up everything the hybrid variants need: the configuration of a case, the data generation, the networks, the loss, the training and the evaluation.

## The task

- **Panel data.** Many patients with one time course each, measured at common sampling times. The patients differ in initial values $u_0$ (for example the dose) and in parameters $p$ of the mechanistic model; the regime of the data (`noise_free` or `noisy`) is a switch of the data file.
- **One network, several inputs and outputs.** The network maps the initial values $u_0$ and the parameters $p$ of a patient to all observables at once, pharmacokinetics and pharmacodynamics, one time at a time (variant B, this page) or as a whole curve (variant [C](c-spline.md)).
- **Split by patient.** 60 % of the patients train the network, 20 % choose its setting (validation) and 20 % take part only in the final evaluation (test); no patient contributes measurements to two parts.

## Two variants

The same network is used in two ways. Variant B (`b_simple_nn`, the default) takes the time as an input; variant [C](c-spline.md) predicts a whole curve at once as splines.

| | inputs of the network | outputs of the network |
| --- | --- | --- |
| B, `b_simple_nn` | time (linear and logarithmic), $u_0$, $p$ | the $K$ observables at that time |

B and C are the same multilayer perceptron with the same hidden layers, loss, error model, training and metrics; only the first and the last layer differ in size. The outputs of both are scaled with one mean and standard deviation per observable over all times. B predicts any time; a curve takes one call per time.

The variant is not part of the network file: it is chosen with `--variant` on the command line and with `VARIANT` in the walk-through, and every run records it in `run.json`.

## Data and network are two files

The code contains no model ids, initial values, units or parameters. A run is described by two TOML files: the **data** in `hybridode/configs/`, what is simulated and measured, and the **network and its training** in `hybridode/configs/network.toml`, how it is learned. Another substance is another data file; another network or training is another network file, which learns the same data without simulating it again.

```toml
--8<-- "hybridode/configs/apixaban.toml"
```

```toml
--8<-- "hybridode/configs/network.toml"
```

The sampling times (`times`) are a list, or `{ start, stop, step }` with both ends included; the files of apixaban and absorption sample every minute, Lotka-Volterra every 0.25. The ids of the initial values, the parameters and the observables are checked against the model before the simulation. `hybridode/configs/absorption.toml` with the same network file `network.toml` is the same variant B on the small [example model](../sbml2jax/generated-module.md) of this documentation.

## Running it

```bash
cd hybridode
uv sync --extra dev
uv run hybridode train configs/apixaban.toml configs/network.toml   # variant b_simple_nn, several minutes on a CPU
```

| command | |
| --- | --- |
| `hybridode generate DATA` | simulates the synthetic data and saves them |
| `hybridode train DATA NETWORK [--variant VARIANT]` | trains the variant (default `b_simple_nn`, C is `c_spline`, the others are described on their pages); generates the synthetic data if they do not exist, trains the network on them and diagnoses it on the training and validation patients |
| `hybridode evaluate RUN` | evaluates a trained run on the test patients, once the model is chosen: adds `test` to its metrics and writes the figures of the test patients |

## Walk-through

[Walk-through of the SimpleNN-Proxy](walkthrough-b-simple-nn.md) follows the small run of `absorption` with `network.toml` through the six steps of the process, configuration, model setup, model data, model tuning, model evaluation and report, with the code of each step. It is the notebook `hybridode/notebooks/walkthrough_b_simple_nn.ipynb`; to run it yourself, open it with the environment of `hybridode/` (`uv sync --extra dev`) and choose the data and the network, for example `apixaban` and the regime `noise_free`, in its first code cell.

## Generated files are not in the repository

Datasets, weights, logs and figures are written below one directory, the environment variable `HYBRIDODE_RUNS` (default `~/.cache/hybridode/runs`). The repository holds what regenerates them: the code, the configuration files and the seed.

```text
$HYBRIDODE_RUNS/
├── datasets/apixaban-e6549c6840/dataset.npz     the synthetic data; the hash names the data settings
└── apixaban/network/b_simple_nn/20261201-151000-7472ac7/   a run: data, network, variant, time and commit
    ├── data.toml          the data as it was run
    ├── network.toml       the network and its training as they were run
    ├── run.json           variant, commit, seed, dataset, patients per part, chosen checkpoint, versions of the packages, device
    ├── weights.eqx        the trained network and error model
    ├── log.csv            training and validation loss
    ├── metrics.json       errors per observable on the training and validation patients, trained error model
    └── learning.png       (`hybridode evaluate` adds `test` and `evaluation` to the metrics and writes report.md, the tables metrics.tsv, metrics_observables.tsv, metrics_mappings.tsv and the figures goodness_of_fit.png, bland_altman.png, residual_boxplot.png, curves.png, test_fits.png, curve_parity.png)
```

The simulated data and the split are the same on every machine. The trained weights can differ in the last digits between a CPU and a GPU.

## How it works

1. **Population** (`hybridode.data.population`): the initial values $u_0$ and the parameters $p$ which vary between the patients are sampled from the distributions of the data file.
2. **Simulation** (`hybridode.data.simulate`): all patients are simulated with the mechanistic model in batches, with one function compiled by `jax.jit` and batched by `jax.vmap`, see [Compilation and batching](../sbml2jax/simulation.md#compilation-and-batching). Normal noise with $\sigma = a + b \cdot y$ is added per observable.
3. **Network** (`hybridode.setup.variants.b_simple_nn`, built from `hybridode.setup.blocks.mlp` and `hybridode.setup.blocks.scaling`): a multilayer perceptron on the initial values and the parameters (and, in variant B only, the time, linear and logarithmic), each standardized on the training patients; positive inputs over a ratio scale enter as logarithm. The scaling constants are part of the network and saved with it.
4. **Loss** (`hybridode.tuning.objective`): `loss = "mse"` is the default of the network file (see below); with `loss = "nll"` it is the negative log-likelihood of the measurements under the combined error model $\sigma_k = a_k + b_k \, |\hat y_k|$. The additive part $a_k$ and the proportional part $b_k$ of every observable are trained with the network, so the optimizer can also lower the loss by declaring an observable noisier than it is; the checkpoint is therefore chosen by one quantity for every loss. Missing measurements are masked. With `loss = "mse"` the loss is the mean squared error in units of the scale of each observable instead, which assumes a constant noise and leaves the error model untrained; `mse_log` is the same on the logarithms, so that small concentrations count as much as the peak. `[training.weights]` weighs the observables, and `noise = "fixed"` sets the error model to the noise of the data instead of training it.
5. **Training** (`hybridode.tuning.fit`): Adam on batches of patients with a decaying learning rate, then L-BFGS on all training patients. The returned model is the one with the lowest mean squared error of the standardized values on the validation patients, whatever loss is trained (`select = "mse"`, the default; with `select = "objective"` the lowest loss). `warmup` raises the learning rate from zero during the first part of the Adam steps; the log records the norm of the gradient at every evaluation. `weight_decay` above 0 in the network file makes the Adam phase AdamW, which decays the weight matrices (not the biases and the error model); `seed` in the network file sets the initial weights and the batches, by default they come from the seed of the data.
6. **Diagnosis** (`hybridode.tuning.diagnostics`) and **evaluation** (`hybridode.evaluation`): errors against the measurements and against the simulated values without noise (`hybridode.setup.blocks.metrics`; the normalized error and R2 relate to the spread of the population, simulated once from a reference sample, so that the parts of the split are comparable), on the training and validation patients while the model is chosen, on the test patients at the end, and the figures. The evaluation measures every part of the split in one format (RMSE and MAE, fold errors and the share within a factor, coverage, the errors in AUC, Cmax and tmax, the noise floor of the generating model, AIC and BIC under a common error model) and writes it as `report.md` with the definitions beside the numbers; the final numbers are the mean and spread over runs with fresh seeds (`hybridode.evaluation.summary`).

`fit` and the loss know nothing about the SimpleNN; the other variants train with the same functions.

## Results

The numbers come from finished runs with the full tuning budget and are measured on the test patients, see [Results](index.md#results). There is a tab for every system and data regime with a published result.

--8<-- "docs/results/b_simple_nn.md"

## What this variant cannot do

The network has no knowledge of the system: it keeps no mass balance and no positivity, its predictions at neighbouring times are linked only by the smoothness of the network, and it cannot be trusted outside the times, initial values and parameters of the training data. This is the reason for the hybrid models: the mechanistic model gives the structure, and a network only replaces a term which is poorly known.

## References

The data this variant learns come from the mechanistic model:

> Myshkina M, *et al.*
> **Apixaban PBPK/PD model.**
> 2026.
> [doi:10.5281/zenodo.18877904](https://doi.org/10.5281/zenodo.18877904)

The networks and the optimizer:

> Kidger P, Garcia C.
> **Equinox: neural networks in JAX via callable PyTrees and filtered transformations.**
> *Differentiable Programming workshop at Neural Information Processing Systems.* 2021.
> [arXiv:2111.00254](https://arxiv.org/abs/2111.00254)

All publications of the project are collected in [References](../references.md).
