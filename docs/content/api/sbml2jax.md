# sbml2jax

Differentiable JAX code for the ODE system of SBML models. Most users need only [`sbml2jax.model`](model.md): `JaxModel`, `Segment` and `SolverSettings`. See [sbml2jax](../sbml2jax/index.md).

| module | content |
| --- | --- |
| [`sbml2jax.model`](model.md) | `JaxModel`, the differentiable model and its simulation; `Segment`, `SolverSettings` |
| [`sbml2jax.convert`](convert.md) | `convert_sbml2jax`, `load_module` |
| [`sbml2jax.sbml`](sbml.md) | reading and preparing SBML with libsbml |
| [`sbml2jax.analysis`](analysis.md) | `analyse`, the ODE system of a model as `ModelSystem` |
| [`sbml2jax.jaxmath`](jaxmath.md) | `translate`, formulas to `jax.numpy` code |
| [`sbml2jax.codegen`](codegen.md) | `generate`, the source of the module |
| [`sbml2jax.variables`](variables.md) | `Names`, the identifiers of the generated code |
| [`sbml2jax.pinned`](pinned.md) | `PinnedModel`, `fetch`, `read_pinned`: models at a fixed commit, downloaded into the cache, and `sbml2jax.cache`, the cache itself |
| [`sbml2jax.cli`](cli.md) | the command line `sbml2jax` |
| [`sbml2jax.testsuite`](testsuite.md) | the SBML test suite harness |

## Package

::: sbml2jax

## Logging and console

::: sbml2jax.log

::: sbml2jax.console
