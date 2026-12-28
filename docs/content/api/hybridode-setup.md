# hybridode.setup

What a model is made of: the configuration of the learning, the building blocks of the networks, the model of each variant and the files of a run. The layers import each other in this order: `config`, `blocks`, `variants`, `io`.

::: hybridode.setup.config

## hybridode.setup.blocks

::: hybridode.setup.blocks.mlp

::: hybridode.setup.blocks.scaling

::: hybridode.setup.blocks.error_model

::: hybridode.setup.blocks.initial

::: hybridode.setup.blocks.ode

::: hybridode.setup.blocks.weights

::: hybridode.setup.blocks.metrics

::: hybridode.setup.blocks.numerics

::: hybridode.setup.blocks.plotting

## hybridode.setup.variants

::: hybridode.setup.variants.base

::: hybridode.setup.variants.a_mechanistic

::: hybridode.setup.variants.b_simple_nn

::: hybridode.setup.variants.c_spline

::: hybridode.setup.variants.d_neural_ode

::: hybridode.setup.variants.e_latent_ode

## hybridode.setup.io

::: hybridode.setup.io.runs

::: hybridode.setup.io.checkpoint

::: hybridode.setup.io.load
