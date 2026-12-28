# hybridode

Neural networks on PK/PD data, in five packages: the data, then the three parts of a model, and the reports on top. A package imports only from those above it in the table, and the tuning and the evaluation never import each other. See [Models](../models/index.md).

| package | content |
| --- | --- |
| [`hybridode.data`](hybridode-data.md) | the configuration of a case, the population, its simulation and the synthetic data, the clinical study data and their split |
| [`hybridode.setup`](hybridode-setup.md) | the configuration of the learning, the building blocks of the networks, the variants and the files of a run |
| [`hybridode.tuning`](hybridode-tuning.md) | the loss, the training, the studies which choose the setting, and the fit of the mechanistic model |
| [`hybridode.evaluation`](hybridode-evaluation.md) | the final assessment on the test patients: metrics, solver checks, uncertainty, extrapolation |
| [`hybridode.reporting`](hybridode-reporting.md) | the report of a variant and the comparison of the variants |

## Command line

The command line `hybridode`, see [Commands](../models/index.md#commands).

::: hybridode.cli
