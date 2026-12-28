# F, Algebraic Equation Proxy

!!! info "Planned"
    Variant F is specified but not built yet. The walk-through follows with the implementation.

With variant F the hybrid models proper begin. The ODE system stays exactly as published, and a network corrects only the algebraic law $w(t) = h(u(t))$ of a derived quantity, the step from the state $u(t)$ to the effects.

| | |
| --- | --- |
| variant id | `f_algebraic` (planned) |
| input | the concentration $C(t)$ which drives the effect |
| network | a factor on the algebraic law $h$ |
| output | the derived quantities $w(t)$ |
| ODE solver in the loss | no |

## The model

For every derived quantity $X$ with its mechanistic law $X^\text{mech}$:

$$
h_{\theta,X}(C) = X^\text{mech}(C) \cdot \exp\bigl(\mathrm{NN}_\theta(l(C))_X - \mathrm{NN}_\theta(l(0))_X\bigr), \qquad
l(C) = \log\bigl(1 + C / C_\text{scale}\bigr)
$$

Because the effects are algebraic, a **static** network replaces them, and no gradient has to run through the solver. If an effect had dynamics of its own, it would become a term of the right-hand side, which is variant [G](g-ude.md) or [H](h-pinn.md). The effect is slaved to the concentration and does not act back on the ODE system, so no solver is needed in the loss: the concentrations are simulated once beforehand, and the network is trained on them as a regression, $\hat w(t) = h_\theta(C(t))$. That makes F the cheapest of the hybrid variants.

## Design decisions

### It starts as the mechanistic law

The network acts **on** the mechanistic law, not instead of it. With a zero last layer the hybrid model is then exactly the published model at the start, which is the rule for every hybrid variant here.

### Without the drug there is no effect

Subtracting the output at $C = 0$ keeps $X(0) = X_\text{ref}$, the value without the drug, whatever the weights do. A law which is zero at $C = 0$ stays zero anyway; there the subtraction fixes the initial slope instead, and it is left out where that slope should be learned.

### The input scale

The concentration spans orders of magnitude between the peak and the terminal phase. The network input is $l(C)$, standardized: that resolves the low concentrations, stays finite at $C = 0$ and is monotone in $C$.

### Monotonicity

A higher concentration of an anticoagulant does not shorten the clotting time, but nothing in a network enforces that, and the data are noisy enough to let it happen. A penalty on the negative part of $\partial h_{\theta,X} / \partial C$, evaluated on a grid of concentrations over the measured range by automatic differentiation, keeps the learned effects monotone.

### One network for several effects

One multilayer perceptron with shared hidden layers corrects all laws which depend on the same concentration at once. Derived quantities such as ratios to the baseline are computed from its outputs rather than learned separately.

## On the three systems

| system | what the network corrects |
| --- | --- |
| Lotka-Volterra | not used: the system has no derived quantity |
| Absorption | the Emax law of the effect `E` |
| Apixaban | the laws of the five coagulation markers |

**Absorption.** The pharmacokinetics `Agut`, `C` and `Aelim` stay fixed, and the readout becomes

$$
E_\theta(C) = \frac{E_\text{max}\, C}{C + EC_{50}} \cdot \exp\bigl(\mathrm{NN}_\theta(l(C)) - \mathrm{NN}_\theta(l(0))\bigr),
$$

trained on the simulated $C$ against the noisy measurements of `E`.

**Apixaban.** The coagulation markers are **not states**: PT, INR, aPTT and mPT are Emax functions of the venous plasma concentration of apixaban ($C$, `Cve_api`), and the anti-Xa activity is linear in it. The shape of these laws is an assumption. The pharmacokinetics are well determined by the plasma, urine and feces data; the effect laws are fitted to far fewer points. That makes them the natural first candidate for a network. It has 1 input, two hidden layers of 16 with `tanh` and 5 outputs. The anti-Xa activity is zero at $C = 0$ anyway; it leaves the subtraction out, so that its initial slope can be learned.

## Implementation

Variant F becomes a module of `hybridode/`, next to those of A to E, and is chosen with `--variant` like them; its id is `f_algebraic`. Its configuration keys, the command and the walk-through are described here once it is built.

## What this variant cannot do

It represents only effects which follow the concentration at once; a delay or a hysteresis needs a state of its own. Because $C(t)$ is held fixed, an error of the pharmacokinetics goes into the inputs of the regression and appears as a wrong effect law.

## Methodology

The full derivation is in [Model setup](../methodology/02-model_setup.md), the instantiation on the three systems in [Model data](../methodology/03-model_data.md).

## References

> Myshkina M, *et al.*
> **Apixaban PBPK/PD model.**
> 2026.
> [doi:10.5281/zenodo.18877904](https://doi.org/10.5281/zenodo.18877904)

> Rackauckas C, Ma Y, Martensen J, Warner C, Zubov K, Supekar R, Skinner D, Ramadhan A, Edelman A.
> **Universal differential equations for scientific machine learning.**
> *arXiv.* 2020;2001.04385.
> [arXiv:2001.04385](https://arxiv.org/abs/2001.04385)

All publications of the project are collected in [References](../references.md).
