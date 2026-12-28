# Models

!!! info "Work package 2, in progress"
    The models are built in the module `hybridode/`, which imports `sbml2jax` as a package; the converter itself stays unchanged. Done so far: the [mechanistic model](a-mechanistic.md) (variant A), the [SimpleNN](b-simple-nn.md) (variants B and C), the [NeuralODE](d-neural-ode.md) (variant D) and the [LatentODE](e-latent-ode.md) (variant E).

A mechanistic model has a state $u(t)$, parameters $p$ and a right-hand side $f$, which is autonomous: the time enters only through the state. A patient is given by the initial values $u_0$ and the parameters $p$ which differ between the patients; derived quantities $w(t) = h(u(t))$ follow from the state without a rate equation of their own. The observables $y(t)$ are the full vector $(u, w)$ or a projection of it, and the measurement $y_\text{obs}(t)$ is that vector with noise, and optionally with gaps, in the regime `noisy` of the data:

$$
\frac{\mathrm{d} u}{\mathrm{d} t} = f\bigl(u(t), p\bigr), \qquad
u(0) = u_0, \qquad
w(t) = h\bigl(u(t)\bigr), \qquad
y_\text{obs}(t) = y(t) + \text{noise}
$$

The variants differ in **which of these parts a neural network replaces**. Nothing in the code is specific to a substance: model, states, parameters and observables are configuration.

## The variants

| variant | the network replaces | network input | network output | kind | status |
| --- | --- | --- | --- | --- | --- |
| [A, mechanistic reference](a-mechanistic.md) | nothing: the published ODE model, simulated with its known parameters; it generates the synthetic data and is the reference which B to E approximate | | | published ODE model | done |
| [B, SimpleNN-Proxy, pointwise](b-simple-nn.md) | the whole ODE system and $h$ | $t$, $u_0$, $p$ | $y(t)$ at that time | data-driven proxy, pointwise | done |
| [C, SimpleNN-Proxy, spline](c-spline.md) | the whole ODE system and $h$ | $u_0$, $p$ | $y$ as a spline over the time | data-driven proxy, spline | done |
| [D, NeuralODE-Proxy](d-neural-ode.md) | the whole ODE system and $h$ | the observables as state, $p$ and the entries of $u_0$ which are no observable (the others are the start) | derivative of the observables | neural ODE | built, trained on the small model and on apixaban |
| [E, LatentODE-Proxy](e-latent-ode.md) | the whole ODE system and $h$ | latent state, $p$ ($u_0$ sets the start) | derivative of the latent state | latent ODE | built, trained on the small model and on apixaban |
| [F, algebraic equation proxy](f-pd-observation.md) | the algebraic laws $h$ of derived quantities | plasma concentration | coagulation markers | hybrid in the observation | planned |
| [G, differential equation proxy, UDE](g-pk-dynamics.md) | single rate terms | states or covariates | rate, or a factor of a rate | UDE, or hybrid in a parameter | planned |
| [H, differential equation proxy, PINN](h-pinn.md) | the same term as G, trained without a solver | $t$, $u_0$, $p$ (state surrogate), as in G (term) | the state, and the term | inverse PINN | planned |
| [I, coupled networks](i-coupled-networks.md) | several terms at once | as in F and G | as in F and G | several networks in one model | planned |

One walk-through runs every variant on one system, side by side and on the same trunk, up to one report per variant and the comparison of all of them: the [comparison of the variants](walkthrough-model-comparison.md). Its default is a small, complete bench, the predator-prey model of Lotka and Volterra, where the mechanistic model (A, which runs with its known parameters) and the tuned B to E are compared in minutes; the same notebook runs on the absorption model and on apixaban.

The progression is deliberate: the mechanism alone (A), no mechanism at all (B and C), learned dynamics without mechanism (D and E), the mechanism kept and only an algebraic law replaced (F), a network inside the ODE system (G), the same term learned without a solver (H), several networks at once (I). B to E are surrogates, which say how much a purely learned model can do and how fast it is; F to I are the hybrid models proper.

## Results

The results are not computed when this site is built: they are taken over from finished reports of `hybridode`, each with the commit, the dataset, the seeds and the tuning budget it was made with. Only runs with the full budget of the protocol are shown; a run with a reduced budget is a demonstration and enters no comparison. The comparisons below use the data regime `noisy` with all states observed.

### Lotka-Volterra

--8<-- "docs/results/lotka_volterra--noisy--comparison.md"

### Absorption

--8<-- "docs/results/absorption--noisy--comparison.md"

### Apixaban

--8<-- "docs/results/apixaban--noisy--comparison.md"

## What all of them share

- **Data**: synthetic data of simulated patients from `hybridode.data` (population, simulation with `sbml2jax`, noise, split by patient), and the measurements of clinical studies through `hybridode.data.studies`. Synthetic data are split by patient and clinical data by study, 60/20/20 into training, validation and test.
- **Loss**: the mean squared error of the standardized observables (the default), the same on the logarithms, or the negative log-likelihood with a combined error model (`hybridode.tuning.objective`); the checkpoint is chosen by one quantity whatever the loss.
- **Training**: Adam, or AdamW, on batches of patients, then L-BFGS on all training patients; the model with the lowest validation loss is kept (`hybridode.tuning.fit`).
- **Networks**: the same network file `hybridode/configs/network.toml` for every variant. A network file describes the network and its training only, never a variant; `--variant` of `hybridode train` says how the network is used. Only this makes the variants comparable on equal terms.

The hybrid variants F to I share in addition:

- **They start as the mechanistic model.** Every network enters as a factor $\exp(\mathrm{NN})$, or $1 + \mathrm{NN}$ where a signed correction is permissible, and its last layer is initialized to zero, so at the start the hybrid model is exactly the published model. A test checks this for every variant.
- **Gradients through the simulation**: `JaxModel` of `sbml2jax` is an equinox module, so a network can be a field of it and the loss is differentiated through the diffrax solver.
- **Small networks**: a few hundred weights, because the mechanism carries most of the structure.

## Where the network acts in sbml2jax

[`JaxModel`](../sbml2jax/simulation.md) is an equinox module, so networks can be added as fields and are trained together with the inputs `p`. Each variant uses one point of it:

| variant | where the network acts |
| --- | --- |
| B, C, D, E | nowhere: the mechanistic model only generates the data |
| F | replaces output columns after `simulate` |
| G, covariates | changes the inputs `p` before `initial(p)` |
| G, absorption | overrides `rhs(t, y, c)`: the network output of the states replaces a constant in `c`, then the mechanistic `rhs` is called |
| H | as G, with a state surrogate which is discarded after the training |
| I | several of the above at once |

## Export

The variants cover the placements which [PEtab SciML](https://petab-sciml.readthedocs.io) ([Persson *et al.* 2026](../references.md#hybrid-models)) provides: pre-initialization hybridization (G as a covariate model), networks in the observables (F) and networks in the right-hand side (G as a UDE, H as its solver-free form and I as a combination). In work package 4 the models are exported in this format and loaded and reproduced in an independent tool. See the [Roadmap](../roadmap.md).
