# A, Mechanistic Reference Model

Variant A integrates the SBML equations with known initial values, covariates and rate parameters. It generates the synthetic data and is the reference for accuracy and speed of the surrogates [B](b-simple-nn.md) to [E](e-latent-ode.md), and the model which the hybrid variants [F](f-algebraic.md) to [I](i-coupled.md) start from.

| | |
| --- | --- |
| variant id | `a_mechanistic` |
| input | initial values $u_0$, parameters $p$, the times |
| network | none |
| output | states $u(t)$, derived quantities $w(t)$ and the observables $y(t)$ |
| ODE solver in the loss | no training |

## The model

$$
\frac{\mathrm{d} u}{\mathrm{d} t} = f\bigl(u(t), p\bigr), \qquad u(t_0) = u_0, \qquad w(t) = h\bigl(u(t)\bigr)
$$

What varies between the trajectories enters by its mathematical role: an initial quantity, for example a dose, is a component of $u_0$, a property which is constant in time is a component of $p$. The reference needs no fit. A calibration on the training data is a run of its own, only for a comparison against a recalibrated mechanistic model.

| question | the answer comes from |
| --- | --- |
| how good is a proxy? | errors against the simulated trajectory and, where available, independent observations |
| how fast is a proxy? | the time one simulated patient costs |
| what has to be reproduced? | the dose dependence and the effects of the patient characteristics |

## Design decisions

### A simulation is one differentiable call

A simulation is one call: output times in, the outputs of the model at those times out. The initial values $u_0$ of a patient, for example the dose, are a **segment**, which starts the integration with them set; the parameters $p$ of a patient are **inputs**, set before it. Because `JaxModel` is an equinox module whose only array field are the inputs, the whole model is one differentiable pytree:

- `jax.jit` compiles the simulation once, and
- `jax.vmap` runs it for a batch of patients at once, which is how the synthetic data are generated, and
- `jax.grad` differentiates any result with respect to every number of the model, without finite differences.

### Two solver settings

The solver which generates the data (`[simulation]` of the data file) and the solver used to predict with A and to time it (`[numerics]`) are configured independently, so the reference is more accurate than what is compared with it. Lotka-Volterra uses Tsit5, the stiff apixaban model Kvaerno5. See [Simulation](../sbml2jax/simulation.md).

## On the three systems

Nothing in the module may depend on one substance, so the same code runs three systems. If a hidden assumption about apixaban creeps into the code, the two small ones are where it shows.

| system | states | derived quantities | what it is for |
| --- | --- | --- | --- |
| Lotka-Volterra | prey `y1` and predator `y2`, both observed | none | oscillation: an error of the phase grows from cycle to cycle; the conserved quantity $V$ checks the solver |
| Absorption | `Agut`, `C`, `Aelim`: one compartment, first-order absorption, linear elimination | the effect `E`, an instantaneous Emax law of `C` | the smallest PK/PD model with an exact mass balance; `Agut` can be hidden to imitate clinical data |
| Apixaban | 51 states of a whole-body model | PT, INR, aPTT, mPT and the anti-Xa activity | the application of the thesis, stiff and with clinical data |

### The apixaban model

The application of the thesis is the flattened whole-body model `apixaban_body_flat.xml`, downloaded at a [pinned commit and checksum](../sbml2jax/models.md) and verified against libRoadRunner in work package 1, see [Apixaban in detail](../sbml2jax/models.md#apixaban-in-detail):

- **51 states**: blood and organ plasma for apixaban and the metabolites M1 and M7, the tissue of lung and rest of the body, the hepatocytes, the intestinal lumen and colon, the excreted amounts, and three dosing states.
- **Elimination**: renal (filtration of the unbound fraction), hepatic (CYP3A4 to M2 and M7, conversion of M2 to M1, biliary excretion) and intestinal (secretion by P-gp and BCRP).
- **Coagulation**: PT, INR, aPTT, mPT and the anti-Xa activity are algebraic functions of the venous plasma concentration `Cve_api` (Emax laws, the anti-Xa activity linear), not states.

The exposure grows **less than proportionally** with the dose, which the model explains by a saturated dissolution of the tablet. That single assumed law is one of the terms which variant [G](g-ude.md) replaces with a network.

## Running it

```bash
cd hybridode
uv run hybridode train configs/absorption.toml --variant a_mechanistic
```

What the commands do, the files of a run and the reports are the same for every variant, see [Running a variant](index.md#running-a-variant). Of the configuration, the following keys matter for this variant and are not read by all of them:

| key | file | |
| --- | --- | --- |
| `numerics.rtol`, `numerics.atol`, `numerics.max_steps` | data file | tolerances of the solver and its step limit |


A takes no network file. The command saves a reference run with the known parameters; only the flag `--fit` calibrates the parameters on the training data, with `--starts` starting points and at most `--iterations` iterations each.

The [walk-through](walkthrough-a-mechanistic.md) shows the state variables, the inputs of a trajectory, the observations, the convergence of the solver and the diagnostics of the reference, each with its code. It is the notebook `hybridode/notebooks/walkthrough_a_mechanistic.ipynb`.

## Results

The numbers come from finished runs of the full protocol and are measured on the test patients, see [Results](index.md#results). There is a tab for every system and data regime with a published result.

--8<-- "docs/results/a_mechanistic.md"

## What this variant cannot do

It is as good as its equations: agreement with the model which generated the data says nothing about clinical validity, which needs independent observations. If only a part of the system is observed, a calibration may not determine every parameter, although the state is still simulated in full.

A treatment group which gets **repeated doses** cannot be simulated yet: a segment can only *set* a value, and a second oral dose has to *add* to what is left undissolved. Of the 112 treatment groups of the 35 apixaban studies, 12 are of this kind. Until `sbml2jax` can add, they are loaded but left out of every comparison.

## Methodology

The full derivation is in [Model setup](../methodology/02-model_setup.md), the three systems with their equations, parameters and distributions in [Model data](../methodology/03-model_data.md) and the fit in [Model tuning](../methodology/04-model-tuning.md). All equations of the apixaban model are in [Appendix A](../methodology/appendix_apixaban.md).

## References

The model itself:

> Myshkina M, *et al.*
> **Apixaban PBPK/PD model.**
> 2026.
> [doi:10.5281/zenodo.18877904](https://doi.org/10.5281/zenodo.18877904)

The reference simulator against which the conversion is verified:

> Welsh C, Xu J, Smith L, König M, Choi K, Sauro HM.
> **libRoadRunner 2.0: a high performance SBML simulation and analysis library.**
> *Bioinformatics.* 2023;39(1):btac770.
> [doi:10.1093/bioinformatics/btac770](https://doi.org/10.1093/bioinformatics/btac770)

All publications of the project are collected in [References](../references.md).
