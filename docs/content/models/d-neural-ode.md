# D, NeuralODE-Proxy

Variant D replaces the whole ODE system by a learned one. It is a proxy and not a hybrid model: no equation of the mechanistic model is kept. What changes against the SimpleNN-Proxy [B](b-simple-nn.md) is **what the network computes**, not the network itself.

| | |
| --- | --- |
| variant id | `d_neural_ode` |
| input | the observables as state, $p$, and the entries of $u_0$ which are no observable |
| network | one multilayer perceptron in place of the whole right-hand side |
| output | the derivative of the observables |
| ODE solver in the loss | yes |

| | B, SimpleNN-Proxy | D, NeuralODE-Proxy |
| --- | --- | --- |
| the network computes | the observables themselves | the **derivative** of the observables |
| the curve comes from | the network, one call per time | a **solver**, which integrates the derivative |
| state of the problem | none, every time stands on its own | the observables, carried through time |
| times which can be asked for | any | any time from the first one on |

## The model

The state of the proxy are the $K$ standardized observables $\tilde y$ themselves. One multilayer perceptron $f_\theta$ is their right-hand side, autonomous, in the normalized time $\tau \in [0, 1]$. The inputs $\tilde x$ of a patient, the parameters $p$ which vary and an initial value which is no observable (a dose into a compartment nobody measures), are constant along the curve:

$$
\frac{\mathrm{d} \hat{\tilde y}}{\mathrm{d} \tau} = f_\theta\bigl(\hat{\tilde y}(\tau),\, \tilde x\bigr), \qquad \hat{\tilde y}(0) = \tilde y_0, \qquad \tau = \frac{t - t_\text{start}}{t_\text{end} - t_\text{start}}
$$

With all states observed this is the learned form of $\mathrm{d}u/\mathrm{d}t = f_\theta(u, p)$, $u(0) = u_0$.

## Design decisions

### The initial value is known, not learned

It is part of the problem, as in the mechanistic model, and no input of the right-hand side where it is the start of an observable. An observable whose initial value varies between the patients (the dose of the absorption model, the populations of Lotka-Volterra) reads it from the inputs of the patient; for the others the start is the mean of the training data at the first time, fixed and saved with the weights (`hybridode.setup.blocks.initial`). A measurement of a single patient is noisy and is a value the model is supposed to predict, so it is never the start.

### The ODE runs in a scaled time

The right-hand side works in $\tau = (t - t_\text{start}) / (t_\text{end} - t_\text{start})$, so the training interval is $[0, 1]$ and the derivatives are of order 1. Without it the derivatives carry the unit of the data, for apixaban per minute over 1440 minutes, which the solver and the optimizer both dislike.

### The ODE runs on standardized observables

There is one mean and standard deviation per observable, so a concentration in mmol/l and a clotting time in seconds are the same size to the network.

### The time is not an input

A neural ODE does not need the time: the state determines the derivative, so the field is autonomous and the time is never an input of the network. That is a condition on the data. A single output which rises and falls, as the plasma concentration of the absorption model, occurs twice with opposite derivatives, and what tells them apart is the amount still in the gut. With the full state vector it is observed; in the projection (`observed = "projected"`) and in clinical data it is not. The output vector then needs a monotone or a second independent state (the cumulative amounts of apixaban, the amount eliminated `Aelim` of the absorption example), and the clock is not added to repair a dataset which lacks one.

This is the **structural assumption** of the variant, and the reason it may fail: the observables must be a sufficient state. With the full state vector of the synthetic data they are. The 20 clinical observables of apixaban are not: the amount in the intestine drives the absorption and is not among them. The cumulative amounts in urine and feces carry part of that information, and how far it carries is a question for the experiment, not for the plan. Variant [E](e-latent-ode.md) answers it differently, with a hidden state of its own. The coagulation markers are algebraic functions of the plasma concentration; as states they get free rate equations of their own, which nothing ties to that law.

### Training with a growing horizon

A neural ODE trained on the whole time course from the start has a hard problem: an error early in the curve is carried along by the solver and grows, so the gradients are long and the first steps are unstable. The training therefore starts on the first part of the time courses and lengthens it stage by stage (`horizons` in the network file, for example `[0.3, 0.6, 1.0]`). The Adam steps are divided between the stages, L-BFGS runs on the last one, and the time axis is **cut** rather than masked, so the early stages are also cheaper.

Everything else is shared with variant B: the data, the loss and its error model, Adam followed by L-BFGS, the metrics and the figures.

## On the three systems

| system | state of the learned ODE | what it tests |
| --- | --- | --- |
| Lotka-Volterra | `y1`, `y2`, the whole state of the system; both starts are inputs of the patient | an autonomous field with closed orbits: an error of the field shows as a phase which drifts from cycle to cycle |
| Absorption | `Agut`, `C`, `Aelim`, `E`; in the projection `C`, `Aelim`, `E`, and the dose enters $f_\theta$ as an input | with `Agut` hidden, the monotone `Aelim` still tells the rise of `C` from its fall |
| Apixaban | the 51 states and five coagulation markers; in the projection the 20 clinical observables | a stiff system, a time axis of 1440 minutes, and in the projection an incomplete state |

## Running it

```bash
cd hybridode
uv run hybridode train configs/absorption.toml configs/network.toml --variant d_neural_ode
```

What the commands do, the files of a run and the reports are the same for every variant, see [Running a variant](index.md#running-a-variant). Of the configuration, the following keys matter for this variant and are not read by all of them:

| key | file | |
| --- | --- | --- |
| `network.output_scale` | network file | factor on the last layer at initialization; without it the variant keeps its own start |
| `training.horizons` | network file | the parts of the time courses which are trained one after the other |
| `numerics.rtol`, `numerics.atol`, `numerics.max_steps` | data file | tolerances of the solver and its step limit, as for A |


The [walk-through](walkthrough-d-neural-ode.md) follows one run through the six steps of the process, each with its code. It is the notebook `hybridode/notebooks/walkthrough_d_neural_ode.ipynb`.

## Results

The numbers come from finished runs of the full protocol and are measured on the test patients, see [Results](index.md#results). There is a tab for every system and data regime with a published result.

--8<-- "docs/results/d_neural_ode.md"

## What this variant cannot do

It has no mass balance and no guarantee that a concentration starts at zero or stays positive. It knows one dose at time zero; further doses would have to enter as jumps of the state at the dosing times. Extrapolation outside the training data is not guaranteed. And it rests on the sufficiency of the observables as a state, which is false in general.

## Methodology

The full derivation is in [Model setup](../methodology/02-model_setup.md), the data and what a partial observation changes in [Model data](../methodology/03-model_data.md), and the growing horizon in [Model tuning](../methodology/04-model-tuning.md).

## References

The form of the model:

> Chen RTQ, Rubanova Y, Bettencourt J, Duvenaud D.
> **Neural ordinary differential equations.**
> *Advances in Neural Information Processing Systems.* 2018;31.
> [arXiv:1806.07366](https://arxiv.org/abs/1806.07366)

The solver and the gradients through it:

> Kidger P.
> **On neural differential equations.**
> PhD thesis, University of Oxford. 2021.
> [arXiv:2202.02435](https://arxiv.org/abs/2202.02435)

All publications of the project are collected in [References](../references.md).
