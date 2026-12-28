# C, SimpleNN-Proxy, spline: a whole curve at once

Variant C is the [SimpleNN-Proxy of variant B](b-simple-nn.md) with another last layer: instead of the observables at one time, the network gives the coefficients of a spline per observable, so one evaluation is the whole curve. It is a proxy without mechanism, like B. What is the same for both (the [task](b-simple-nn.md#the-task), [data and network as two files](b-simple-nn.md#data-and-network-are-two-files), the [generated files](b-simple-nn.md#generated-files-are-not-in-the-repository) and [how it works](b-simple-nn.md#how-it-works)) is on the page of B.

## The spline output

| | inputs of the network | outputs of the network |
| --- | --- | --- |
| C, `c_spline` | $u_0$, $p$ | $n_c$ spline coefficients per observable, $n_c \times K$ values |

C predicts a whole curve in one call as a sum of fixed cubic B-splines, $\hat y_k(t) = \sum_{b=1}^{n_c} c_{bk} \beta_b(t)$ of the standardized values, with the coefficients $c_{bk}$ from the network. The curve is smooth by construction and exists at any time from the first to the last sampling time. The knots are equally spaced in $\log(1 + t / \Delta t)$ with the smallest sampling interval $\Delta t$, dense early. $n_c$ is `basis_functions` of `[network]` (12 by default): too few round off steep parts, too many let the curve wiggle.

The outputs are scaled with one mean and standard deviation per observable over all times, as in B.

## Running it

Environment, data and network files as in [B](b-simple-nn.md#running-it); only the variant differs:

```bash
cd hybridode
uv run hybridode train configs/apixaban.toml configs/network.toml --variant c_spline
```

The run directory is `<data>/<network>/c_spline/<time>-<commit>`.

## Walk-through

[Walk-through of the spline variant](walkthrough-c-spline.md) is the notebook `hybridode/notebooks/walkthrough_c_spline.ipynb`.

## Results

The numbers come from finished runs with the full tuning budget and are measured on the test patients, see [Results](index.md#results). There is a tab for every system and data regime with a published result.

--8<-- "docs/results/c_spline.md"

## What this variant cannot do

It cannot predict a time outside the first and the last sampling time, where its basis is not defined. Like B it keeps no mass balance and no positivity.

## References

As for [B](b-simple-nn.md#references).
