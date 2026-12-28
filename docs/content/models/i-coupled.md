# I, Hybrid, Coupled Networks

!!! info "Planned"
    Variant I is specified but not built yet. The walk-through follows with the implementation.

Variant I puts several networks into the same model, for example two rate terms of variant [G](g-ude.md) together with the effect network of variant [F](f-algebraic.md), and trains them through the ODE solver.

| | |
| --- | --- |
| variant id | `i_coupled` (planned) |
| input | as in F and G |
| network | several, in the right-hand side, the parameters and the algebraic laws |
| output | rates, factors and derived quantities |
| ODE solver in the loss | yes |

## The model

$$
\frac{\mathrm{d} u}{\mathrm{d} t} = f\bigl(u(t), p(\theta_p), \mathrm{NN}_{\theta_1}, \dots, \mathrm{NN}_{\theta_k}\bigr), \qquad w(t) = h_{\theta_h}\bigl(u(t)\bigr)
$$

## Design decisions

### Every network alone first

All networks are trained together through the ODE solver. Their last layers start at zero, so the coupled model starts as the mechanistic one wherever the networks are factors (on Lotka-Volterra they replace the terms, as in G). Before that every network is validated alone, as variant F or G, while the other parts stay mechanistic: a network which does not learn its term alone will not do so next to others.

### Identifiability

If two learned terms influence the same observables, their networks can compensate each other and still fit the data perfectly. A renal and a hepatic clearance network cannot be told apart from the plasma concentration alone: more renal excretion and less hepatic metabolism give almost the same plasma curve. What separates them is data which observe the two paths **independently**, that is the excreted amounts in urine against those in feces.

This is why the choice of the combination is not free. It has to be made together with the data which can resolve it, and a combination whose parts are not separable by any available measurement is not a useful model, however well it fits.

## On the three systems

| system | the coupled networks | what separates them |
| --- | --- | --- |
| Lotka-Volterra | one network for the interaction in the prey, one for that in the predator, with unknown linear rates next to them | both states are measured |
| Absorption | the absorption flux of G and the effect law of F, optionally a factor of the clearance | the cumulative amount `Aelim` separates the kinetics from the effect |
| Apixaban | the dissolution of the tablet and the clearance factors of G, the coagulation laws of F | urine and feces amounts, and the plasma concentration |

**Lotka-Volterra.** In G one network has both interaction terms as outputs; here each equation has its own. The question is whether the two and the linear rates can still be told apart from an oscillating time course.

**Absorption.** A wrong flux and a wrong effect law can look alike in `E`. The measured `C` and `Aelim` say which of them it is.

**Apixaban.** The combination is the dissolution of the tablet and the clearance factors of [G](g-ude.md) with the coagulation laws of [F](f-algebraic.md). The urine amounts resolve the renal clearance, the feces amounts of apixaban against those of M2, which leaves the liver only with the bile, separate absorption from metabolism, and the plasma concentration separates the exposure from the response.

## Implementation

Variant I becomes a module of `hybridode/`, next to those of A to E, and is chosen with `--variant` like them; its id is `i_coupled`. Its configuration keys, the command and the walk-through are described here once it is built.

## What this variant cannot do

Its limit is not what it can represent but what the data determine: networks which compensate each other give the same curves and different learned terms. An error of the mechanism in one place can also leak into a network in another. Several networks in one ODE add up their cost and their effect on the stiffness, so they have to be small and regularized.

## Methodology

The full derivation is in [Model setup](../methodology/02-model_setup.md), the instantiation on the three systems in [Model data](../methodology/03-model_data.md) and the training in [Model tuning](../methodology/04-model-tuning.md).

## References

> Rackauckas C, Ma Y, Martensen J, Warner C, Zubov K, Supekar R, Skinner D, Ramadhan A, Edelman A.
> **Universal differential equations for scientific machine learning.**
> *arXiv.* 2020;2001.04385.
> [arXiv:2001.04385](https://arxiv.org/abs/2001.04385)

> Giampiccolo S, Reali F, Fochesato A, Iacca G, Marchetti L.
> **Robust parameter estimation and identifiability analysis with hybrid neural ordinary differential equations in computational biology.**
> *npj Systems Biology and Applications.* 2024;10:139.
> [doi:10.1038/s41540-024-00460-3](https://doi.org/10.1038/s41540-024-00460-3)

All publications of the project are collected in [References](../references.md).
