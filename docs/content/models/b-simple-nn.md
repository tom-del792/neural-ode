# B, SimpleNN-Proxy, Pointwise

A neural network learns the time courses of simulated patients directly, one time at a time. There is no right-hand side, no state and no solver: the network maps the time, the initial values $u_0$ and the parameters $p$ of a patient to all observables at once, pharmacokinetics and pharmacodynamics. B is the simplest surrogate and the default of `--variant`.

| | |
| --- | --- |
| variant id | `b_simple_nn` |
| input | time (linear and logarithmic), $u_0$, $p$ |
| network | one multilayer perceptron in place of the whole model |
| output | the $K$ observables at that time |
| ODE solver in the loss | no |

## The model

$$
\hat{\tilde y}_k(t) = \mathrm{NN}_\theta\bigl(\tilde t,\, \tilde t_\text{log},\, \tilde u_0,\, \tilde p\bigr)_k, \qquad
t_\text{log} = \log\Bigl(1 + \frac{t - t_0}{\Delta t}\Bigr)
$$

A tilde marks a standardized quantity, and $\Delta t$ is the smallest sampling interval. Every measurement is one training sample, so the training is a plain regression. B predicts any time; a curve takes one call per time.

## Design decisions

### The time enters twice

$t_\text{log}$ follows from $t$ and carries no new information, but it is a deliberate encoding of two time scales. On a linear axis a steep early phase, such as the absorption, is squeezed into a small part of the input range, where a smooth network cannot resolve it. On a logarithmic axis alone the late part is squeezed instead. With both, the network resolves the early phase finely and the late one evenly. Adding 1 avoids the singularity at $t_0$, dividing by $\Delta t$ makes the ratio dimensionless.

### Scaling is part of the network

Every input is standardized on the training patients; positive inputs over a ratio scale, such as a dose, enter as logarithm. The outputs are scaled with one mean and standard deviation per observable over all times. The scaling constants are saved with the weights (`hybridode.setup.blocks.scaling`).

### The same network as C

B and [C](c-spline.md) are the same multilayer perceptron with the same hidden layers, loss, error model, training and metrics; only the first and the last layer differ in size.

| | inputs of the network | outputs of the network |
| --- | --- | --- |
| B, `b_simple_nn` | time (linear and logarithmic), $u_0$, $p$ | the $K$ observables at that time |
| C, `c_spline` | $u_0$, $p$ | $n_c$ spline coefficients per observable |

## On the three systems

| system | inputs besides the time | outputs |
| --- | --- | --- |
| Lotka-Volterra | the initial values of `y1` and `y2` | `y1`, `y2` |
| Absorption | the dose, the initial value of `Agut` | `Agut`, `C`, `Aelim`, `E` |
| Apixaban | dose, body weight, renal function, cirrhosis | the 51 states and five coagulation markers |

With `vary_parameters = true` the rates of the two small systems vary as well and are inputs. Where only a part of the system is observed (`observed = "projected"`), the output layer shrinks to the observables. An output for a hidden state would never get a gradient, so the hidden states are left out, and the network learns their effect without representing them.

## Running it

```bash
cd hybridode
uv run hybridode train configs/absorption.toml configs/network.toml   # b_simple_nn is the default
```

What the commands do, the files of a run and the reports are the same for every variant, see [Running a variant](index.md#running-a-variant). Of the configuration, the following keys matter for this variant and are not read by all of them:

| key | file | |
| --- | --- | --- |
| `network.output_scale` | network file | factor on the last layer at initialization; without it the variant keeps its own start |


The [walk-through](walkthrough-b-simple-nn.md) follows one run through the six steps of the process, each with its code. It is the notebook `hybridode/notebooks/walkthrough_b_simple_nn.ipynb`.

## Results

The numbers come from finished runs of the full protocol and are measured on the test patients, see [Results](index.md#results). There is a tab for every system and data regime with a published result.

--8<-- "docs/results/b_simple_nn.md"

## What this variant cannot do

The network has no knowledge of the system: it keeps no mass balance and no positivity, its predictions at neighbouring times are linked only by the smoothness of the network, and it cannot be trusted outside the times, initial values and parameters of the training data. $u_0$ and $p$ are one flat input, so it cannot tell an initial value from a rate. Networks of this kind learn slow changes first and sharp ones late. A schedule of several doses has no place in the fixed list of inputs.

This is the reason for the hybrid models: the mechanistic model gives the structure, and a network only replaces a term which is poorly known.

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
