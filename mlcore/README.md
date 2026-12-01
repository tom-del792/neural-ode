# mlcore

Generic machine learning building blocks in JAX, shared by the modules of the
monorepo (`hybridode` today, possibly simulation based inference later). Nothing
here knows a mechanistic model or a substance: the modules train the arrays of
any [equinox](https://docs.kidger.site/equinox/) pytree on a loss.

| Module | Content |
| --- | --- |
| `mlcore.mlp` | multilayer perceptron, vector to vector (`zero_last` starts it at zero) |
| `mlcore.scaling` | `Scaler`: standardization of inputs and outputs, constants saved with the weights |
| `mlcore.loss` | `gaussian_nll`, `ErrorModel` (sigma = a + b\|y\|), `mean_squared_error` |
| `mlcore.fit` | `fit`: Adam / AdamW on batches, then L-BFGS, best validation model |
| `mlcore.checkpoint` | `save_weights`, `load_weights` |

## Installation

```bash
cd mlcore
uv sync --extra dev
uv run pytest
```

Other modules depend on it as a package (`[tool.uv.sources]` with a path to
`../mlcore`), never by importing its files.

## License

MIT, see [LICENSE](LICENSE).
