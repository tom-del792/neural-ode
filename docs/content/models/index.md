# Models

!!! info "Work package 2, in progress"
    The models are built in the module `hybridode/`, which imports `sbml2jax` as a package; the converter itself stays unchanged. Done so far: the [mechanistic model](a-mechanistic.md) (variant A), the [SimpleNN](b-simple-nn.md) (variants B and C), the [NeuralODE](d-neural-ode.md) (variant D) and the [LatentODE](e-latent-ode.md) (variant E).

!!! tip "Methodology"
    These pages describe the models as they are built. The full derivation is in the chapters [Introduction](../methodology/01-introduction.md), [Model setup](../methodology/02-model_setup.md) with the variants and [Model data](../methodology/03-model_data.md) with the systems and the data regimes.

A mechanistic model has a state $u(t)$, parameters $p$ and a right-hand side $f$, which is autonomous: the time enters only through the state. A patient is given by the initial values $u_0$ and the parameters $p$ which differ between the patients; derived quantities $w(t) = h(u(t))$ follow from the state without a rate equation of their own. The observables $y(t)$ are the full vector $(u, w)$ or a projection of it, and the measurement $y_\text{obs}(t)$ is that vector with noise, and optionally with gaps, in the regime `noisy` of the data:

$$
\frac{\mathrm{d} u}{\mathrm{d} t} = f\bigl(u(t), p\bigr), \qquad
u(0) = u_0, \qquad
w(t) = h\bigl(u(t)\bigr), \qquad
y_\text{obs}(t) = y(t) + \text{noise}
$$

The variants differ in **which of these parts a neural network replaces**. Nothing in the code is specific to a substance: model, states, parameters and observables are configuration.

## The variants

**Architecture and computation**

| variant | family | state of the model | what the network does: inputs → outputs | ODE solver: training / prediction | status |
| --- | --- | --- | --- | --- | --- |
| [A, mechanistic reference](a-mechanistic.md) | mechanistic ODE | $u(t)$, all states | no network; the known $f$ and $h$ generate the synthetic data | no training / yes | done |
| [B, SimpleNN-Proxy, pointwise](b-simple-nn.md) | direct surrogate | none, every time stands on its own | replaces the whole model: $t$, $t_\text{log}$, $u_0$, $p$ → $y(t)$ at that time | no / no | done |
| [C, SimpleNN-Proxy, spline](c-spline.md) | direct surrogate | none, the whole curve at once | replaces the whole model: $u_0$, $p$ → $n_c$ spline coefficients per observable | no / no | done |
| [D, NeuralODE-Proxy](d-neural-ode.md) | neural ODE | the observables $y(t)$ | replaces the whole right-hand side: $y$, $p$, hidden entries of $u_0$ → $\mathrm{d}y/\mathrm{d}\tau$ | yes / yes | done |
| [E, LatentODE-Proxy](e-latent-ode.md) | neural ODE, latent | latent $z(t)$ with `latent_size` components | replaces the whole model by three networks: encoder $u_0$, $p$ → $z(0)$; right-hand side $z$, $p$ → $\mathrm{d}z/\mathrm{d}\tau$; decoder $z$ → $y$ | yes / yes | done |
| [F, algebraic equation proxy](f-algebraic.md) | hybrid, algebraic law | $u(t)$, all states, mechanistic | corrects the law $h$: $C(t)$ → factor on the derived quantities $w(t)$ | no, $C(t)$ is simulated once beforehand / yes, for $C(t)$ | planned |
| [G, differential equation proxy, UDE](g-ude.md) | hybrid, UDE | $u(t)$, all states | learns one term of $f$: states, $p$ → rate or its factor; or a parameter: $u_0$, $p$ → factor of $p_j$ | yes / yes | planned |
| [H, differential equation proxy, PINN](h-pinn.md) | hybrid, inverse PINN | $u_\phi(t) \approx u(t)$ in the training, $u(t)$ after it | learns the term of G; a second network $t$, $u_0$, $p$ → $u_\phi(t)$ takes the place of the solver and is discarded | no / yes | planned |
| [I, coupled networks](i-coupled.md) | hybrid, several networks | $u(t)$, all states | learns several terms at once, in $f$, $p$ and $h$, each as in F or G | yes / yes | planned |

**Structural properties**

| variant | start | hidden states, derived quantities $w(t)$ | times which can be asked for | conservation laws, meaning |
| --- | --- | --- | --- | --- |
| [A](a-mechanistic.md) | known $u_0$ | all states are simulated, $w = h(u)$ exactly | any from $t_0$ on, extrapolates with the equations | hold as in the model; states and parameters have a meaning |
| [B](b-simple-nn.md) | $u_0$ is only an input | hidden states are left out; $w$ is an output like any other | any, but not reliable outside the sampled window | none; nothing to interpret |
| [C](c-spline.md) | $u_0$ is only an input | as B | only from the first to the last sampling time | none, but smooth curves; nothing to interpret |
| [D](d-neural-ode.md) | known: read from the inputs where it varies, else one fixed value from the training data; not trained | hidden states cannot be represented; $w$ gets a free rate equation | any from the start on, extrapolation not guaranteed | none; the state is the observables, the field is a black box |
| [E](e-latent-ode.md) | learned: the encoder, or one trained $z_0$ where all start alike; the loss ties the decoded start to the known one | $z$ can carry hidden states; $w$ is a static function of $z$ | as D | none; $z$ has no meaning and is not unique |
| [F](f-algebraic.md) | known $u_0$; starts as the mechanistic law | all states are simulated; $w$ is what is learned | as A; the law is only known in the measured range of $C$ | hold, $f$ is untouched; the learned law can be read off |
| [G](g-ude.md) | known $u_0$; starts as the mechanistic model ¹ | all states are simulated, $w = h(u)$ | any from $t_0$ on; the term is only known where data reached | hold where a flux is corrected ¹; the learned term has a place and a meaning |
| [H](h-pinn.md) | $u_0$ by a penalty, or exactly by construction; term as in G ¹ | hidden states of $u_\phi$ are held by the residual of the ODE alone | in the training its window; after it as G | only up to the residual in the training, after it as G; meaning as G |
| [I](i-coupled.md) | as G ¹ | all states are simulated; $w$ can be learned too | as G | as G ¹; meaning only if the data separate the terms |

¹ On Lotka-Volterra the networks of G to I replace the interaction terms instead of scaling them. There the model starts without an interaction, not as the mechanistic one, and the structure of the interaction guarantees nothing.

One walk-through runs every variant on one system, side by side and on the same trunk, up to one report per variant and the comparison of all of them: the [comparison of the variants](walkthrough-model-comparison.md). Its default is a small, complete bench, the predator-prey model of Lotka and Volterra, where the mechanistic model (A, which runs with its known parameters) and the tuned B to E are compared in minutes; the same notebook runs on the absorption model and on apixaban.

The progression is deliberate: the mechanism alone (A), no mechanism at all (B and C), learned dynamics without mechanism (D and E), the mechanism kept and only an algebraic law replaced (F), a network inside the ODE system (G), the same term learned without a solver (H), several networks at once (I). B to E are surrogates, which say how much a purely learned model can do and how fast it is; F to I are the hybrid models proper.

## On which systems

The same code runs three systems: the predator-prey model of Lotka and Volterra, a one-compartment absorption model with an effect, and the whole-body model of apixaban.

| variant | Lotka-Volterra | Absorption | Apixaban |
| --- | --- | --- | --- |
| A | reference | reference | reference |
| B to E | the whole model | the whole model | the whole model |
| F | not used, there is no derived quantity | the effect `E` | the five coagulation markers |
| G, H | both interaction terms | the absorption flux | the dissolution of the tablet, or the clearance |
| I | one network per interaction term | absorption flux and effect | dissolution, clearance and coagulation markers |

## Results

The results are not computed when this site is built: they are taken over from finished reports of `hybridode`, each with the commit, the dataset, the seeds and the tuning budget it was made with. Only runs with the full budget of the protocol are shown; a run with a reduced budget is a demonstration and enters no comparison. There is a tab for every system and data regime with a published comparison.

--8<-- "docs/results/comparisons.md"

## What all of them share

- **Panel data.** Many patients with one time course each. The patients differ in initial values $u_0$ (for example the dose) and in parameters $p$. The data are simulated and noisy or `noise_free`, all states or a projection of them, or they are the measurements of clinical studies (`hybridode.data.studies`).
- **Split.** Synthetic data are split by patient and clinical data by study, 60/20/20: the first part trains the network, the second chooses its setting (validation), the third takes part only in the final evaluation (test).
- **Networks.** The same network file for every variant. Only this makes the variants comparable on equal terms.
- **One pipeline.** The loss, the training and the evaluation know nothing about a variant; what is particular to one is declared in its module.

The hybrid variants F to I share in addition:

- **They start as the mechanistic model.** Every network enters as a factor $\exp(\mathrm{NN})$, or $1 + \mathrm{NN}$ where a signed correction is permissible, and its last layer is initialized to zero, so at the start the hybrid model is exactly the published model. A test of every variant will check this. The exception is Lotka-Volterra in G to I, where the networks replace the interaction terms instead of scaling them.
- **Gradients through the simulation**: `JaxModel` of `sbml2jax` is an equinox module, so a network can be a field of it and the loss is differentiated through the diffrax solver.
- **Small networks**: a few hundred weights, because the mechanism carries most of the structure.

## Running a variant

### Data and network are two files

The code contains no model ids, initial values, units or parameters. A run is described by two TOML files: the **data** in `hybridode/configs/`, what is simulated and measured, and the **network and its training** in `hybridode/configs/network.toml`, how it is learned. Another substance is another data file; another network or training is another network file, which learns the same data without simulating it again.

```toml
--8<-- "hybridode/configs/apixaban.toml"
```

```toml
--8<-- "hybridode/configs/network.toml"
```

The sampling times (`times`) are a list, or `{ start, stop, step }` with both ends included; the files of apixaban and absorption sample every minute, Lotka-Volterra every 0.25. The ids of the initial values, the parameters and the observables are checked against the model before the simulation.

A network file describes the network and its training only, never a variant; `--variant` of `hybridode train` says how the network is used, and every run records it in `run.json`. A key which only some variants read, such as `basis_functions` of C or `horizons` of D and E, has a default, so one file serves all of them. A takes no network file.

### Commands

```bash
cd hybridode
uv sync --extra dev
uv run hybridode train configs/absorption.toml configs/network.toml --variant d_neural_ode
```

| command | |
| --- | --- |
| `hybridode generate DATA` | simulates the synthetic data and saves them |
| `hybridode train DATA NETWORK [--variant VARIANT]` | trains the variant (default `b_simple_nn`) and diagnoses it on the training and validation patients; generates the synthetic data if they do not exist |
| `hybridode evaluate RUN` | evaluates a trained run on the test patients, once the model is chosen |

### How a run works

1. **Population** (`hybridode.data.population`): the initial values $u_0$ and the parameters $p$ which vary between the patients are sampled from the distributions of the data file.
2. **Simulation** (`hybridode.data.simulate`): all patients are simulated with the mechanistic model in batches, with one function compiled by `jax.jit` and batched by `jax.vmap`, see [Compilation and batching](../sbml2jax/simulation.md#compilation-and-batching). Normal noise with $\sigma = a + b \cdot y$ is added per observable.
3. **Model** (`hybridode.setup.variants`, built from `hybridode.setup.blocks`): the network or networks of the variant, one module each. The inputs are standardized on the training patients; positive inputs over a ratio scale enter as logarithm. The scaling constants are part of the model and saved with it.
4. **Loss** (`hybridode.tuning.objective`): `loss = "mse"` is the default of the network file; with `loss = "nll"` it is the negative log-likelihood of the measurements under the combined error model $\sigma_k = a_k + b_k \, |\hat y_k|$. The additive part $a_k$ and the proportional part $b_k$ of every observable are trained with the network, so the optimizer can also lower the loss by declaring an observable noisier than it is; the checkpoint is therefore chosen by one quantity for every loss. Missing measurements are masked. With `loss = "mse"` the loss is the mean squared error in units of the scale of each observable instead, which assumes a constant noise and leaves the error model untrained; `mse_log` is the same on the logarithms, so that small concentrations count as much as the peak. `[training.weights]` weighs the observables, and `noise = "fixed"` sets the error model to the noise of the data instead of training it.
5. **Training** (`hybridode.tuning.fit`): Adam on batches of patients with a decaying learning rate, then L-BFGS on all training patients. The returned model is the one with the lowest mean squared error of the standardized values on the validation patients, whatever loss is trained (`select = "mse"`, the default; with `select = "objective"` the lowest loss). `warmup` raises the learning rate from zero during the first part of the Adam steps; the log records the norm of the gradient at every evaluation. `weight_decay` above 0 in the network file makes the Adam phase AdamW, which decays the weight matrices (not the biases and the error model); `seed` in the network file sets the initial weights and the batches, by default they come from the seed of the data.
6. **Diagnosis** (`hybridode.tuning.diagnostics`) and **evaluation** (`hybridode.evaluation`): errors against the measurements and against the simulated values without noise (`hybridode.setup.blocks.metrics`; the normalized error and R2 relate to the spread of the population, simulated once from a reference sample, so that the parts of the split are comparable), on the training and validation patients while the model is chosen, on the test patients at the end, and the figures. The evaluation measures every part of the split in one format (RMSE and MAE, fold errors and the share within a factor, coverage, the errors in AUC, Cmax and tmax, the noise floor of the generating model, AIC and BIC under a common error model) and writes it into the folder of the run; the final numbers are the mean and spread over runs with fresh seeds (`hybridode.evaluation.summary`).

The setting of a variant is chosen by studies of many such runs (`hybridode.tuning.study`), which only see the training and validation patients.

### Where the files go

Nothing which is generated is in the repository. It holds what regenerates the files: the code, the configuration files and the seed. There are two places, one for the runs and one for the reports.

**Runs** are written below the environment variable `HYBRIDODE_RUNS` (default `~/.cache/hybridode/runs`), by the training (step 4 of the walk-throughs) and the evaluation (step 5):

```text
$HYBRIDODE_RUNS/
├── datasets/absorption-<hash>/dataset.npz   the synthetic data; the hash names the data settings
└── absorption/network/b_simple_nn/20261201-151000-7472ac7/   a run: data, network, variant, time and commit
    ├── data.toml          the data as it was run
    ├── network.toml       the network and its training as they were run
    ├── run.json           variant, commit, seed, dataset, patients per part, chosen checkpoint, versions, device
    ├── weights.eqx        the trained network and error model
    ├── log.csv            training and validation loss
    ├── metrics.json       errors per observable; `hybridode evaluate` adds those on the test patients
    ├── learning.png       the losses over the training
    └── ...                from `hybridode evaluate`: the evaluation of this one run, with report.md, metrics*.tsv
                           and figures such as goodness_of_fit.png, test_fits.png and curve_parity.png
```

A run of A has no network, so it lies in `<data>/a_mechanistic/`.

**Reports** are written by step 6 of the walk-throughs (`hybridode.reporting`), not by the command line. A report covers one variant with all its final runs and the studies which chose its setting. It has a folder of its own in `hybridode/.reports/`, or below `HYBRIDODE_REPORTS`, and is never overwritten:

```text
hybridode/.reports/
├── 20261201-170000--b_simple_nn--absorption/   a variant: time, variant and data
│   ├── report.md, report.pdf       the report
│   ├── report.json                 the same numbers, with the commit, the dataset, the seeds and the tuning budget
│   └── goodness-of-fit.png, ...    the figures, copied from the runs, with hyphens in their names
└── 20261201-180000--comparison--absorption/    the comparison of the variants: comparison.md
```

The report of a single run in its run folder has the numbers of one seed; results are quoted from the reports in `.reports/` only, and only they are [published here](../development.md#published-results).

The simulated data and the split are the same on every machine. The trained weights can differ in the last digits between a CPU and a GPU.

## Where the network acts in sbml2jax

[`JaxModel`](../sbml2jax/simulation.md) is an equinox module, so networks can be added as fields and are trained together with the inputs `p`. Each variant uses one point of it:

| variant | where the network acts |
| --- | --- |
| B, C, D, E | nowhere: the mechanistic model only generates the data |
| F | replaces output columns after `simulate` |
| G, parameter form | changes the inputs `p` before `initial(p)` |
| G, rate form | overrides `rhs(t, y, c)`: the network output of the states replaces a constant in `c`, then the mechanistic `rhs` is called |
| H | as G, with a state surrogate which is discarded after the training |
| I | several of the above at once |

## Export

The variants cover the placements which [PEtab SciML](https://petab-sciml.readthedocs.io) ([Persson *et al.* 2026](../references.md#hybrid-models)) provides: pre-initialization hybridization (G as a covariate model), networks in the observables (F) and networks in the right-hand side (G as a UDE, H as its solver-free form and I as a combination). In work package 4 the models are exported in this format and loaded and reproduced in an independent tool. See the [Roadmap](../roadmap.md).
