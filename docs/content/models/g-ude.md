# G, Differential Equation Proxy, UDE

!!! info "Planned"
    Variant G is specified but not built yet. The walk-through follows with the implementation.

Variant G puts a network inside the ODE system. The structure of the model, its mass balances and all its other equations stay; one poorly known term is learned. This is a universal differential equation in the sense of [Rackauckas *et al.*](../references.md#hybrid-models).

| | |
| --- | --- |
| variant id | `g_ude` (planned) |
| input | states, or known properties of a patient |
| network | one term of the right-hand side, or a factor of a parameter |
| output | a rate, or a factor of a rate |
| ODE solver in the loss | yes |

## The model

A term of the right-hand side which depends on the state is replaced by a network and evaluated in **every solver step**. A parameter $p_j$ which depends on known properties of a patient instead gets a learned factor and is evaluated **once before the simulation**:

$$
\frac{\mathrm{d} u}{\mathrm{d} t} = f\bigl(u(t), p, \mathrm{NN}_\theta(u(t), p)\bigr)
\qquad \text{or} \qquad
p_j = p_j^\text{mech} \cdot \exp\bigl(\mathrm{NN}_\theta(u_0, p)_j\bigr)
$$

## Design decisions

### A rate, not a state

The right-hand side stays autonomous: the time is no input of the network. In both forms the network output enters a **rate, not a state**, and through a positive function. That is what keeps the physics: no drug is created or destroyed, no rate turns negative, and with a zero last layer the model starts as the published one. The exception is Lotka-Volterra, where the network replaces the terms instead of scaling them, see below.

### Mass balance

Where the network corrects a flux, that flux leaves one state and enters another, so whatever the network does, everything that leaves the source arrives in the target. The network changes how fast, never how much there is.

### Smooth

`tanh` keeps the right-hand side smooth, which the adaptive step size and the implicit solver need.

### Parameters next to the network

Selected unknown parameters of the mechanism can be estimated together with the weights. Then the network and the parameter can explain the same data, which has to be checked and not assumed.

## On the three systems

| system | what the network replaces or corrects | form |
| --- | --- | --- |
| Lotka-Volterra | both interaction terms $-\beta u_1 u_2$ and $+\gamma u_1 u_2$ | rate, from the state |
| Absorption | the absorption flux $k_a A_\text{gut}$ | rate, from the state |
| Apixaban | the dissolution of the tablet, or the renal and hepatic clearance | rate from the state, or factor of a parameter |

### Lotka-Volterra: the interaction

As in [Giampiccolo *et al.*](../references.md#hybrid-models), the linear terms of the single species stay and one network with two outputs replaces the interaction:

$$
\frac{\mathrm{d} u_1}{\mathrm{d} t} = \alpha u_1 + \mathrm{NN}_\theta(\tilde u)_1, \qquad
\frac{\mathrm{d} u_2}{\mathrm{d} t} = \mathrm{NN}_\theta(\tilde u)_2 - \delta u_2
$$

$\delta$ is known, and $\alpha$ can be estimated together with the network. Here the network replaces the terms instead of correcting them by a factor, because no mechanistic form is assumed. So the sign of the terms is learned too, and with a zero last layer the model starts without an interaction, not as the published one.

### Absorption: the flux out of the gut

$$
v_\text{abs} = k_a A_\text{gut} \cdot \exp\bigl(\mathrm{NN}_\theta(\tilde A_\text{gut}, \tilde k_a)\bigr), \qquad
\frac{\mathrm{d} A_\text{gut}}{\mathrm{d} t} = -v_\text{abs}, \qquad
\frac{\mathrm{d} C}{\mathrm{d} t} = \frac{v_\text{abs} - CL \cdot C}{V}
$$

The mass balance holds and the flux stays positive. Data simulated with another absorption law, for example a saturable one, show whether the network finds it. This small system is the bench on which G, through a solver, is compared with [H](h-pinn.md), without one.

### Apixaban: the dissolution of the tablet

Apixaban shows a less than dose-proportional exposure at high doses, which the published model explains by a saturated dissolution. With the undissolved dose $D_\text{tab}$ (a state), its molar mass $M_r$, the dissolution rate constant $K_\text{a,dis}$ and the half-saturation dose $D_{50}$:

$$
v_\text{tab}^\text{mech} = \frac{K_\text{a,dis}}{60} \cdot \frac{D_\text{tab}/M_r}{1 + D_\text{tab}/D_{50}}, \qquad
k^\text{mech}(D_\text{tab}) = \frac{K_\text{a,dis}}{60} \cdot \frac{1}{1 + D_\text{tab}/D_{50}}
$$

The saturation law $1/(1 + D/D_{50})$ is one assumed form among many. A small network (1 input, two hidden layers of 8, 1 output, 97 weights) learns a log correction of the rate constant from the scaled undissolved dose alone, so the rate stays a law of the state:

$$
v_\text{tab} = k^\text{mech}(D_\text{tab}) \cdot \exp\bigl(\mathrm{NN}_\theta(D_\text{tab}/D_{50})\bigr) \cdot \frac{D_\text{tab}}{M_r}
$$

Why this form:

- **Mass balance.** The network changes only the flux between the undissolved dose and the intestinal lumen, so everything that leaves the tablet arrives in the lumen.
- **Non-negative, and zero without a dose.** The exponential is positive and $D_\text{tab} \ge 0$, so the flux cannot turn negative and is zero for $D_\text{tab} = 0$, whatever the network does. It cannot move drug back into the tablet.

$D_\text{tab}$ is a state, so the network is evaluated in every solver step and inside the Jacobian of the implicit solver. This is the most expensive network of the thesis, and in `sbml2jax` terms the hybrid model overrides `rhs(t, y, c)`: the network output replaces the constant `GU__Ka_dis_api`, then the mechanistic right-hand side is called. That is also the principle of PEtab SciML, where a network output replaces a model parameter.

Data: the dose escalation studies from 2.5 to 50 mg, which show the saturation, and tablet against oral solution, where the solution bypasses the dissolution and so fixes the rest of the absorption. A test on Synthetic Data simulates data with a *different* saturation law and checks that the network recovers it; in work package 3 the learned rate is plotted against $D_\text{tab}$ and compared with the assumed law.

### Apixaban: renal and hepatic clearance

The published model lets the patient characteristics act through fixed laws: the renal excretion of apixaban is linear in the renal function, cirrhosis acts on the liver only through `f_cirrhosis`, and the body weight scales organ volumes and flows. These are simple assumptions, and how strongly a covariate changes the exposure is exactly what the studies in special populations measure.

A small network of the covariates

$$
c = \Bigl( \log f_\text{renal},\; f_\text{cirrhosis},\; \log\frac{\mathrm{BW}}{\mathrm{BW}_\text{ref}} \Bigr) \in \mathbb{R}^3
$$

(3 inputs, two hidden layers of 8, 2 outputs, 122 weights) gives two log factors, which scale the mechanistic rates of the renal excretion and the hepatic metabolism by CYP3A4. A healthy reference patient has $c$ close to zero; renal function and body weight enter as logarithms because they live on a ratio scale. The form of the equations is unchanged, and the two factors are constant in time.

Data: the studies in renal and hepatic impairment and on body weight. With few groups, the evaluation is on left-out groups, and the learned factors are compared with a simple parametric covariate model.

## Implementation

Variant G becomes a module of `hybridode/`, next to those of A to E, and is chosen with `--variant` like them; its id is `g_ude`. Its configuration keys, the command and the walk-through are described here once it is built.

## What this variant cannot do

The gradient runs through the solver, and with a term which depends on the state the network is evaluated in every step of it: that is expensive, and a network can make the system stiff during the training. On an oscillating system a long time course has many local minima. And a learned term which fits the data is not yet the true one: with a parameter estimated next to it, or without data on what follows from the term, it is not determined.

## Methodology

The full derivation is in [Model setup](../methodology/02-model_setup.md), the instantiation on the three systems in [Model data](../methodology/03-model_data.md) and the training in [Model tuning](../methodology/04-model-tuning.md).

## References

> Rackauckas C, Ma Y, Martensen J, Warner C, Zubov K, Supekar R, Skinner D, Ramadhan A, Edelman A.
> **Universal differential equations for scientific machine learning.**
> *arXiv.* 2020;2001.04385.
> [arXiv:2001.04385](https://arxiv.org/abs/2001.04385)

> Persson S, Snelling B, Philipps M, Weindl D, Cvijovic M, Hasenauer J, Pathirana D, Fröhlich F.
> **PEtab SciML: an exchange format for specifying and training dynamic scientific machine learning models.**
> *arXiv.* 2026;2608.20184.
> [arXiv:2608.20184](https://arxiv.org/abs/2608.20184)

> Giampiccolo S, Reali F, Fochesato A, Iacca G, Marchetti L.
> **Robust parameter estimation and identifiability analysis with hybrid neural ordinary differential equations in computational biology.**
> *npj Systems Biology and Applications.* 2024;10:139.
> [doi:10.1038/s41540-024-00460-3](https://doi.org/10.1038/s41540-024-00460-3)

All publications of the project are collected in [References](../references.md).
