# I, hybrid with coupled networks: several learned terms at once

!!! info "Planned"
    Variant I is specified but not built yet. The walk-through follows with the implementation.

Variant I puts several networks into the same model, for example two rate terms of variant [G](g-pk-dynamics.md) together with the effect network of variant [F](f-pd-observation.md), and trains them through the ODE solver:

$$
\frac{\mathrm{d} u}{\mathrm{d} t} = f\bigl(u(t), p(\theta_p), \mathrm{NN}_{\theta_1}, \dots, \mathrm{NN}_{\theta_k}\bigr), \qquad w(t) = h_{\theta_h}\bigl(u(t)\bigr)
$$

## Training

All networks are trained together through the ODE solver. Their last layers start at zero, so the coupled model starts as the mechanistic one. Before that every network is validated alone, as variant F or G, while the other parts stay mechanistic: a network which does not learn its term alone will not do so next to others.

## The real difficulty: identifiability

If two learned terms influence the same observables, their networks can compensate each other and still fit the data perfectly. A renal and a hepatic clearance network cannot be told apart from the plasma concentration alone: more renal excretion and less hepatic metabolism give almost the same plasma curve. What separates them is data which observe the two paths **independently**, that is the excreted amounts in urine against those in feces.

This is why the choice of the combination is not free. It has to be made together with the data which can resolve it, and a combination whose parts are not separable by any available measurement is not a useful model, however well it fits.

For apixaban the combination is the dissolution of the tablet and the clearance factors of [G](g-pk-dynamics.md) with the coagulation laws of [F](f-pd-observation.md). The urine amounts resolve the renal clearance, the feces amounts of apixaban against those of M2, which leaves the liver only with the bile, separate absorption from metabolism, and the plasma concentration separates the exposure from the response.

## References

> Rackauckas C, Ma Y, Martensen J, Warner C, Zubov K, Supekar R, Skinner D, Ramadhan A, Edelman A.
> **Universal differential equations for scientific machine learning.**
> *arXiv.* 2020;2001.04385.
> [arXiv:2001.04385](https://arxiv.org/abs/2001.04385)

All publications of the project are collected in [References](../references.md).
