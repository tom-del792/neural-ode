# E, LatentODE-Proxy

Variant E keeps everything of [D](d-neural-ode.md) except the middle: the ODE no longer runs on the observables but on a latent state of its own. An encoder sets its start, or one trained vector where every trajectory starts alike, and a decoder reads the observables from it.

| | |
| --- | --- |
| variant id | `e_latent_ode` |
| input | $u_0$, $p$ |
| network | encoder $e_\phi$ (or a trained start $z_0$), right-hand side $f_\theta$ and decoder $d_\psi$ in place of the whole model |
| output | the observables, read from the latent state |
| ODE solver in the loss | yes |

| | D, NeuralODE-Proxy | E, LatentODE-Proxy |
| --- | --- | --- |
| state of the ODE | the observables | a latent state of `latent_size` components |
| networks | one, the right-hand side | three: encoder, right-hand side and decoder (a trained vector takes the place of the encoder where every trajectory has the same observed start) |
| initial value | known: the initial value of the patient where it varies, else the mean of the training data at the first time | the encoder of $(u_0, p)$ where an observable has a varying initial value, else a trained vector; a residual in the loss holds the decoded start at the known initial value |
| state has a meaning | yes | no |
| quantities which are not observed | cannot be represented | can be carried by the state |

## The model

The proxy carries a latent state $z \in \mathbb{R}^{n_z}$. An encoder $e_\phi$ of the inputs $(u_0, p)$ gives its initial value (one trained vector $z_0$ takes its place where no observable has an initial value which varies), a network $f_\theta$ is its right-hand side, and a decoder $d_\psi$ gives the observables:

$$
z(0) = e_\phi(u_0, p) \;\text{ or }\; z_0, \qquad
\frac{\mathrm{d} z}{\mathrm{d} \tau} = f_\theta\bigl(z(\tau),\, p\bigr), \qquad
\hat{\tilde y}(\tau) = d_\psi\bigl(z(\tau)\bigr)
$$

The normalized time $\tau \in [0, 1]$, the scaling of the inputs and the standardization of the observables are the same as in D; only the networks in the middle are new.

This is a **deterministic** latent ODE. It is not the variational model of Rubanova *et al.*, whose encoder reads a measured time series backwards in time and whose latent state is a distribution. That encoder has no counterpart here: at prediction time there is no time series, only a dose and a few covariates. The structural argument that does carry over is the one of Dupont *et al.*: there are simple functions a neural ODE cannot represent on the space of the observables alone, and giving the ODE more dimensions removes the obstacle, because in the larger space the trajectories need not cross.

## What it fixes about D

### The quantity nobody measures

Where only a part of the system is observed, the observables are not a sufficient state. In the clinical data of apixaban the amount in the intestine drives the absorption and is never measured, so D has nowhere to put it and has no clock to stand in for it: the time is never an input. In E it is one of the $n_z$ components, learned rather than assumed away.

### The initial value

The initial value of the observables is known, as in D, and the loss holds the decoded value of $z(0)$ at it (`start_error`). Where it is the same for every patient, $z_0$ is a trained vector. Where an observable has an initial value which varies between the patients (the dose of absorption, the populations of Lotka-Volterra) an encoder reads $(u_0, p)$ and sets the start per patient; that is built from the property of the data and not from the variant.

### The algebraic quantities

The decoder is a static function of the latent state, so the effect `E` or the coagulation markers follow from the state and get no rate equation of their own, as they do in D.

The right-hand side is autonomous: the state can encode where on the curve the solution is.

## Design decisions

### The networks have the same hidden layers

The network file names one `width` and one `depth`, and the right-hand side and the decoder (and the encoder, where there is one) use them; only `latent_size` is read in addition. The same file therefore serves B, D and E, which is what keeps the comparison fair. The price is in the parameter count: at equal width and depth E has more parameters than D, and that belongs in any comparison which calls the two "the same size".

### `latent_size` is a structural choice, not a capacity knob

The hidden layers dominate the parameter count; what it decides is what the state can carry, the degrees of freedom of the dynamics behind the observables. The network file starts with 4.

### The decoder starts small, not zero

The weights of its last layer are scaled by 0.01 at initialization, so the first curves are flat near the mean of the measurements instead of wild. Zero would be wrong here, although the hybrid variants F to I use it: with a zero last layer the prediction does not depend on the latent state, so the gradient with respect to it vanishes and neither the encoder nor the right-hand side is trained in the first step.

## On the three systems

| system | start of the latent state | what the latent state is for |
| --- | --- | --- |
| Lotka-Volterra | the encoder, `y1` and `y2` start at another value for every patient | two dimensions would do; the others are free, so the comparison with D shows what the detour costs |
| Absorption | the encoder with all states observed; one trained $z_0$ in the projection, where every observable starts at zero | in the projection it carries the hidden `Agut`; the effect `E` is a static function of it |
| Apixaban | the encoder with all states observed, because the dose is the start of a state; one trained $z_0$ in the projection | a few components in place of 51 states, and the hidden amount in the intestine |

## Running it

```bash
cd hybridode
uv run hybridode train configs/absorption.toml configs/network.toml --variant e_latent_ode
```

What the commands do, the files of a run and the reports are the same for every variant, see [Running a variant](index.md#running-a-variant). Of the configuration, the following keys matter for this variant and are not read by all of them:

| key | file | |
| --- | --- | --- |
| `network.output_scale` | network file | factor on the last layer at initialization; without it the variant keeps its own start |
| `network.latent_size` | network file | $n_z$, the components of the latent state |
| `training.horizons` | network file | the parts of the time courses which are trained one after the other |
| `numerics.rtol`, `numerics.atol`, `numerics.max_steps` | data file | tolerances of the solver and its step limit, as for A |


The [walk-through](walkthrough-e-latent-ode.md) follows one run through the six steps of the process, each with its code. It is the notebook `hybridode/notebooks/walkthrough_e_latent_ode.ipynb`.

## Results

The numbers come from finished runs of the full protocol and are measured on the test patients, see [Results](index.md#results). There is a tab for every system and data regime with a published result.

--8<-- "docs/results/e_latent_ode.md"

## What this variant cannot do

The latent state has **no meaning and is not unique**: other triples of start, right-hand side and decoder give the same observables, and the state can be rotated and rescaled as long as the decoder compensates. For a proxy, whose purpose is speed and accuracy, that is acceptable, but nothing can be read off the learned dynamics. This is the dividing line to variants F to I, where the network sits in a place which has a meaning.

In D the state is the observables, so the start is anchored in the data; here only the residual of the start in the loss ties $z(0)$ to the measured values at the first time. Everything else is as in D: no mass balance, no guarantee of positivity, one dose at time zero, and no guaranteed extrapolation.

## Methodology

The full derivation is in [Model setup](../methodology/02-model_setup.md), the data and what a partial observation changes in [Model data](../methodology/03-model_data.md), and the training in [Model tuning](../methodology/04-model-tuning.md).

## References

The latent ODE, of which this is the deterministic form:

> Rubanova Y, Chen RTQ, Duvenaud D.
> **Latent ordinary differential equations for irregularly-sampled time series.**
> *Advances in Neural Information Processing Systems.* 2019;32.
> [arXiv:1907.03907](https://arxiv.org/abs/1907.03907)

Why extra dimensions help:

> Dupont E, Doucet A, Teh YW.
> **Augmented neural ODEs.**
> *Advances in Neural Information Processing Systems.* 2019;32:3140-3150.
> [arXiv:1904.01681](https://arxiv.org/abs/1904.01681)

The form of the learned dynamics:

> Chen RTQ, Rubanova Y, Bettencourt J, Duvenaud D.
> **Neural ordinary differential equations.**
> *Advances in Neural Information Processing Systems.* 2018;31.
> [arXiv:1806.07366](https://arxiv.org/abs/1806.07366)

All publications of the project are collected in [References](../references.md).
