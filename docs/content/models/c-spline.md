# C, SimpleNN-Proxy, Spline

Variant C is the SimpleNN-Proxy of [B](b-simple-nn.md) with another last layer: instead of the observables at one time, the network gives the coefficients of a spline per observable, so one evaluation is the whole curve. It is a proxy without mechanism, like B.

| | |
| --- | --- |
| variant id | `c_spline` |
| input | $u_0$, $p$ |
| network | one multilayer perceptron in place of the whole model |
| output | $n_c$ spline coefficients per observable, $n_c \times K$ values |
| ODE solver in the loss | no |

## The model

$$
\hat{\tilde y}_k(t) = \sum_{b=1}^{n_c} c_{bk}\, \beta_b(t), \qquad c = \mathrm{NN}_\theta(\tilde u_0, \tilde p) \in \mathbb{R}^{n_c \times K}
$$

The $\beta_b$ are fixed cubic B-splines, which are not negative and sum to one. The time enters only through them, never through the network. A training sample is a whole trajectory: the values of the basis at the sampling times are computed once as a matrix $B$, and the curve is the product $B\,c$.

## Design decisions

### The knots are dense early

The knots are equally spaced in $t_\text{log} = \log(1 + (t - t_0) / \Delta t)$ with the smallest sampling interval $\Delta t$, the same time axis as in B. That puts the resolution where the curves bend most.

### The number of basis functions

$n_c$ is `basis_functions` of `[network]` (12 by default): too few round off steep parts, too many let the curve wiggle on noisy data. It is a choice of structure and is tuned as such.

### Smooth by construction

The curve has two continuous derivatives and exists at any time from the first to the last sampling time. The outputs are scaled with one mean and standard deviation per observable over all times, as in B.

## On the three systems

| system | inputs | curves |
| --- | --- | --- |
| Lotka-Volterra | the initial values of `y1` and `y2` | `y1`, `y2`; the knots are dense early, but the oscillation goes on to the end, so $n_c$ has to resolve the last cycles too |
| Absorption | the dose, the initial value of `Agut` | `Agut`, `C`, `Aelim`, `E`; the early knots resolve the absorption |
| Apixaban | dose, body weight, renal function, cirrhosis | the 51 states and five coagulation markers over 24 hours |

With `vary_parameters = true` the rates of the two small systems are inputs as well. Where only a part of the system is observed, the network gives coefficients for the observables only, as in B.

## Running it

```bash
cd hybridode
uv run hybridode train configs/absorption.toml configs/network.toml --variant c_spline
```

What the commands do, the files of a run and the reports are the same for every variant, see [Running a variant](index.md#running-a-variant). Of the configuration, the following keys matter for this variant and are not read by all of them:

| key | file | |
| --- | --- | --- |
| `network.output_scale` | network file | factor on the last layer at initialization; without it the variant keeps its own start |
| `network.basis_functions` | network file | $n_c$, the number of cubic B-splines per curve |


The [walk-through](walkthrough-c-spline.md) follows one run through the six steps of the process, each with its code. It is the notebook `hybridode/notebooks/walkthrough_c_spline.ipynb`.

## Results

The numbers come from finished runs of the full protocol and are measured on the test patients, see [Results](index.md#results). There is a tab for every system and data regime with a published result.

--8<-- "docs/results/c_spline.md"

## What this variant cannot do

It cannot predict a time outside the first and the last sampling time, where its basis is not defined; clinical groups with a longer time course do not fit into it. Like B it keeps no mass balance and no positivity, does not tell an initial value from a rate, and has no place for a schedule of several doses.

## Methodology

The full derivation is in [Model setup](../methodology/02-model_setup.md), the data and what a partial observation changes in [Model data](../methodology/03-model_data.md), and the loss and the training in [Model tuning](../methodology/04-model-tuning.md).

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
