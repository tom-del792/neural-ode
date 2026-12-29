"""Figures which show where and how a model is wrong, for every model, and what is particular to a class.

All of them use the test patients and the measured points, as the measures do. The curve between the
measurements appears only where the truth of simulated data is drawn beside it (the extremes, the scans).
Every observable is drawn, however many there are: a figure never selects from the output vector.
"""

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from scipy.stats import norm

from hybridode.data.dataset import TEST, SyntheticData
from hybridode.evaluation.oscillation import extrema
from hybridode.evaluation.pkpd_metrics import auc
from hybridode.setup.blocks.metrics import nan_mean
from hybridode.setup.blocks.plotting import (
    INK,
    LIMIT,
    MECHANISTIC,
    MUTED,
    NETWORK,
    TOLERANCE,
    draw_comparison_curves,
    page_path,
    pages,
    save_figure,
    style_axis,
)

#: the palette of the lines of several observables, which a figure with more of them repeats with a
#: different line style
COLORS = ("#2a78d6", "#eb6834", "#2e9d6a", "#8a5cc2", "#c9a227", "#d6477d")
LINE_STYLES = ("-", "--", ":", "-.")
#: the share of the window which the early times of the structure diagnostics show
EARLY_SHARE = 0.05


def _grid(n: int, columns: int = 3) -> tuple[Figure, np.ndarray]:
    """A figure with `n` axes in rows of at most `columns`, the unused ones hidden."""
    n_columns = min(n, columns)
    n_rows = -(-n // n_columns)
    figure = Figure(figsize=(3.0 * n_columns + 0.4, 2.5 * n_rows + 0.6), layout="constrained")
    axes = figure.subplots(n_rows, n_columns, squeeze=False)
    for axis in axes.flat[n:]:
        axis.set_visible(False)
    return figure, axes


def patient_errors(synthetic: SyntheticData, prediction: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """The error of every patient against the truth at the measured points, `(n_subjects, n_observables)`.

    The root mean squared difference of the prediction and the values without noise over the measured
    points of the patient, relative to the spread of the population (`nan` where nothing was measured).
    """
    squared = np.where(synthetic.mask, (prediction - synthetic.y_clean) ** 2, np.nan)
    return np.sqrt(nan_mean(squared, axis=1)) / scale


def extreme_rows(synthetic: SyntheticData, prediction: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """The rows of the patients with the smallest, the median and the largest error, in this order."""
    error = nan_mean(patient_errors(synthetic, prediction, scale), axis=1)
    order = np.argsort(np.where(np.isfinite(error), error, np.inf))
    n = int(np.isfinite(error).sum())
    return order[[0, (n - 1) // 2, n - 1]]


def plot_error_over_time(path: Path, synthetic: SyntheticData, prediction: np.ndarray, title: str) -> None:
    """The error at each sampling time, from the measured points of the patients, with the noise.

    The line of the noise is the error of the measurements themselves against the truth, which is what a
    model without error would show at that time. A model is bad where its line leaves that one.

    Where the data carry no noise the measurements are the truth: there the noise is zero at every time,
    a line on the axis which says nothing, so it is left out and the panel shows the error of the model
    against the truth alone.
    """
    with np.errstate(invalid="ignore"):
        noise_of = {
            k: np.sqrt(
                nan_mean(
                    np.where(
                        synthetic.mask[..., k],
                        (synthetic.y_clean[..., k] - synthetic.y[..., k]) ** 2,
                        np.nan,
                    ),
                    axis=0,
                )
            )
            for k in range(len(synthetic.y_names))
        }
    has_noise = any(bool(np.nanmax(values) > 0) for values in noise_of.values() if np.isfinite(values).any())
    for page, shown in enumerate(pages(len(synthetic.y_names))):
        figure, axes = _grid(len(shown))
        for axis, k in zip(axes.flat, shown, strict=False):
            style_axis(axis)
            mask = synthetic.mask[..., k]
            with np.errstate(invalid="ignore"):
                model = np.sqrt(
                    nan_mean(np.where(mask, (prediction[..., k] - synthetic.y[..., k]) ** 2, np.nan), axis=0)
                )
            if has_noise:
                axis.plot(
                    synthetic.times,
                    noise_of[k],
                    color=MECHANISTIC,
                    linestyle="--",
                    linewidth=1.4,
                    label="noise (generating model)",
                )
            axis.plot(synthetic.times, model, color=NETWORK, linewidth=1.6, label="model")
            axis.set_title(synthetic.y_names[k], fontsize=8, color=INK, loc="left")
            axis.set_xlabel("time", fontsize=8, color=INK)
        label = "RMSE against the data" if has_noise else "RMSE against the truth"
        axes[0, 0].set_ylabel(label, fontsize=8, color=INK)
        if has_noise:
            axes[0, 0].legend(fontsize=7, frameon=False, labelcolor=INK)
        figure.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
        save_figure(figure, page_path(path, page))


def plot_error_by_input(
    path: Path, synthetic: SyntheticData, prediction: np.ndarray, scale: np.ndarray, title: str
) -> None:
    """The error of every patient against the truth over each input: where in the inputs the model is wrong.

    A point is a patient, the line the median in four groups of equal size; the error is relative to the
    spread of the population. A rise at the edge of an input is a model which does not reach its extremes.
    """
    for page, shown in enumerate(pages(len(synthetic.y_names))):
        errors = patient_errors(synthetic, prediction, scale)
        n_inputs = len(synthetic.x_names)
        figure = Figure(figsize=(2.3 * n_inputs + 0.8, 1.9 * len(shown) + 1.0), layout="constrained")
        axes = figure.subplots(len(shown), n_inputs, squeeze=False)
        for i, k in enumerate(shown):
            for j in range(n_inputs):
                axis = axes[i, j]
                style_axis(axis)
                x, y = synthetic.x[:, j], errors[:, k]
                good = np.isfinite(y)
                axis.scatter(x[good], y[good], s=7, color=NETWORK, alpha=0.5, linewidths=0)
                order = np.argsort(x[good])
                for part in np.array_split(order, 4):
                    if len(part):
                        axis.plot(
                            [x[good][part].min(), x[good][part].max()],
                            [np.median(y[good][part])] * 2,
                            color=MECHANISTIC,
                            linewidth=2,
                        )
                if synthetic.log_x[j]:
                    axis.set_xscale("log")
                if i == len(shown) - 1:
                    axis.set_xlabel(synthetic.x_names[j], fontsize=8, color=INK)
            axes[i, 0].set_ylabel(f"{synthetic.y_names[k]}\nerror / spread", fontsize=8, color=INK)
        figure.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
        save_figure(figure, page_path(path, page))


def plot_calibration(
    path: Path,
    synthetic: SyntheticData,
    prediction: np.ndarray,
    sigma: np.ndarray,
    title: str,
    levels: int = 20,
) -> dict[str, float]:
    """The share of the measurements inside an interval of the error model against the nominal share.

    For a model which has found the noise, the share inside the central interval of a given probability
    is that probability, so the lines lie on the diagonal. Above it the model claims more noise than there
    is, below it less. The two points of the coverage in the tables (68 % and 95 %) are two points of it.

    Args:
        path: File of the figure.
        synthetic: The patients.
        prediction: Predictions of the shape of `synthetic.y`.
        sigma: The standard deviation of the error model of every prediction, of its shape.
        title: Title of the figure.
        levels: How many probabilities are checked.

    Returns:
        For every observable the mean absolute distance from the diagonal.
    """
    nominal = np.linspace(0.05, 0.99, levels)
    z = norm.ppf(0.5 + nominal / 2)
    figure = Figure(figsize=(4.2, 4.2), layout="constrained")
    axis = figure.subplots()
    style_axis(axis)
    axis.plot([0, 1], [0, 1], color=MUTED, linewidth=1.0)
    distance = {}
    for k in range(len(synthetic.y_names)):
        color, style = COLORS[k % len(COLORS)], LINE_STYLES[(k // len(COLORS)) % len(LINE_STYLES)]
        mask = synthetic.mask[..., k]
        ratio = np.abs(synthetic.y[..., k] - prediction[..., k])[mask] / sigma[..., k][mask]
        empirical = np.asarray([np.mean(ratio <= level) for level in z])
        axis.plot(nominal, empirical, color=color, linestyle=style, linewidth=1.5, label=synthetic.y_names[k])
        distance[synthetic.y_names[k]] = float(np.mean(np.abs(empirical - nominal)))
    axis.set_xlabel("probability of the interval", fontsize=8, color=INK)
    axis.set_ylabel("share of the measurements inside", fontsize=8, color=INK)
    axis.set_aspect("equal")
    axis.legend(fontsize=7, frameon=False, labelcolor=INK)
    figure.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    save_figure(figure, path)
    return distance


def plot_pkpd_parity(
    path: Path, synthetic: SyntheticData, prediction: np.ndarray, title: str, oscillation: bool = False
) -> None:
    """AUC, Cmax and tmax of the predicted curve against those of the simulated one, one point per patient."""
    for page, shown in enumerate(pages(len(synthetic.y_names))):
        figure = Figure(figsize=(8.0, 2.4 * len(shown) + 0.8), layout="constrained")
        axes = figure.subplots(len(shown), 3, squeeze=False)
        for i, k in enumerate(shown):
            predicted, truth = prediction[..., k], synthetic.y_clean[..., k]
            pairs = (
                ("AUC", auc(synthetic.times, truth), auc(synthetic.times, predicted)),
                ("Cmax", truth.max(axis=-1), predicted.max(axis=-1)),
                ("tmax", synthetic.times[truth.argmax(axis=-1)], synthetic.times[predicted.argmax(axis=-1)]),
            )
            if oscillation:
                ranges = np.ptp(truth, axis=1)
                ref, estimate = (extrema(synthetic.times, c, ranges) for c in (truth, predicted))
                pairs = tuple(
                    (label, ref[:, index], estimate[:, index])
                    for index, label in ((1, "period"), (3, "mean peak"), (4, "mean trough"))
                )
            for j, (label, true, hat) in enumerate(pairs):
                axis = axes[i, j]
                style_axis(axis)
                valid = np.isfinite(true) & np.isfinite(hat)
                true, hat = true[valid], hat[valid]
                if not true.size:
                    axis.set_title(f"{synthetic.y_names[k]}: {label} (no valid pairs)")
                    continue
                low, high = min(true.min(), hat.min()), max(true.max(), hat.max())
                axis.plot([low, high], [low, high], color=MUTED, linewidth=1.0)
                axis.scatter(true, hat, s=8, color=NETWORK, alpha=0.6, linewidths=0)
                axis.set_title(f"{synthetic.y_names[k]}: {label}", fontsize=8, color=INK, loc="left")
                if i == len(shown) - 1:
                    axis.set_xlabel("simulated", fontsize=8, color=INK)
                if j == 0:
                    axis.set_ylabel("network", fontsize=8, color=INK)
        figure.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
        save_figure(figure, page_path(path, page))


def scan_inputs(train: np.ndarray, quantiles: Sequence[float] = (0.1, 0.5, 0.9)) -> np.ndarray:
    """The inputs of the scans, `(n_inputs, n_levels, n_inputs)`.

    Scan `j` varies input `j` over the quantiles of the training patients and keeps the others at their
    median.
    """
    levels = np.quantile(train, quantiles, axis=0)
    x = np.tile(np.median(train, axis=0), (train.shape[1], len(quantiles), 1))
    for j in range(train.shape[1]):
        x[j, :, j] = levels[:, j]
    return x


def plot_scans(
    path: Path,
    times: np.ndarray,
    inputs: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
    x_names: tuple[str, ...],
    y_names: tuple[str, ...],
    title: str,
) -> None:
    """The effect of each input on the time courses, in the model and in the network.

    Every column is a scan of one input over its low, middle and high value (the darker, the higher), the
    others at their median. This is the dose dependence and the covariate effect, which a surrogate has to
    reproduce and the mechanistic model has by construction. Every level draws the network as a wide
    transparent band with the mechanistic curve as a fine dashed line above it (`draw_comparison_curves`),
    so that the levels are told apart by their brightness and the two models by their line, not by one
    hiding the other.

    Args:
        path: File of the figure.
        times: Times of the curves.
        inputs: Inputs of the scans `(n_inputs, n_levels, n_inputs)`, as `scan_inputs`.
        truth: Simulated curves `(n_inputs, n_levels, n_times, n_observables)`.
        prediction: Predicted curves, of the same shape.
        x_names: Names of the inputs.
        y_names: Names of the observables.
        title: Title of the figure.
    """
    n_levels = inputs.shape[1]
    for page, shown in enumerate(pages(len(y_names))):
        figure = Figure(figsize=(2.5 * len(x_names) + 0.8, 1.8 * len(shown) + 1.2), layout="constrained")
        axes = figure.subplots(len(shown), len(x_names), sharex=True, squeeze=False)
        alphas = np.linspace(0.45, 1.0, n_levels)
        for i, k in enumerate(shown):
            for j in range(len(x_names)):
                axis = axes[i, j]
                style_axis(axis)
                for level in range(n_levels):
                    mechanistic, network = draw_comparison_curves(
                        axis,
                        times,
                        truth[j, level, :, k],
                        times,
                        prediction[j, level, :, k],
                        alpha=alphas[level],
                    )
                if i == 0:
                    values = " / ".join(f"{v:.3g}" for v in inputs[j, :, j])
                    axis.set_title(f"{x_names[j]}: {values}", fontsize=7, color=INK, loc="left")
                if i == len(shown) - 1:
                    axis.set_xlabel("time", fontsize=8, color=INK)
            axes[i, 0].set_ylabel(y_names[k], fontsize=8, color=INK)
        figure.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
        figure.legend(
            [mechanistic, network],
            ["mechanistic model", "network"],
            loc="outside lower center",
            ncols=2,
            frameon=False,
            fontsize=8,
            labelcolor=INK,
        )
        save_figure(figure, page_path(path, page))


def plot_solver_steps(path: Path, steps: np.ndarray, title: str) -> None:
    """How many solver steps the solve of each test patient takes: the stiffness the learned field has."""
    figure = Figure(figsize=(4.4, 3.0), layout="constrained")
    axis = figure.subplots()
    style_axis(axis)
    axis.hist(steps, bins=min(20, max(len(np.unique(steps)), 3)), color=NETWORK, alpha=0.8)
    axis.set_xlabel("solver steps of a patient", fontsize=8, color=INK)
    axis.set_ylabel("patients", fontsize=8, color=INK)
    figure.suptitle(
        f"{title}, mean {steps.mean():.0f}, largest {steps.max():.0f}",
        fontsize=9,
        color=INK,
        x=0.01,
        ha="left",
    )
    save_figure(figure, path)


def plot_latent_inputs(
    path: Path, z0: np.ndarray, x: np.ndarray, x_names: tuple[str, ...], title: str
) -> np.ndarray:
    """What the encoder of a latent ODE has put into the initial latent state: its relation to the inputs.

    The cell is the correlation of a component of the initial state with an input over the patients; the
    column on the right is the share of its variance which the inputs explain linearly (R2). A component
    which no input explains is constant or built from the inputs in a nonlinear way, which this does not show.

    Returns:
        The R2 of every component.
    """
    n_latent = z0.shape[1]
    with np.errstate(invalid="ignore"):
        corr = np.asarray(
            [
                [
                    np.corrcoef(z0[:, a], x[:, b])[0, 1] if z0[:, a].std() > 0 and x[:, b].std() > 0 else 0.0
                    for b in range(x.shape[1])
                ]
                for a in range(n_latent)
            ]
        )
    design = np.column_stack([x, np.ones(len(x))])
    r2 = np.zeros(n_latent)
    for a in range(n_latent):
        if z0[:, a].var() > 0:
            beta, *_ = np.linalg.lstsq(design, z0[:, a], rcond=None)
            r2[a] = 1 - np.var(z0[:, a] - design @ beta) / z0[:, a].var()
    figure = Figure(figsize=(0.9 * x.shape[1] + 3.0, 0.5 * n_latent + 1.6), layout="constrained")
    axis = figure.subplots()
    image = axis.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
    axis.set_xticks(range(x.shape[1]), x_names, fontsize=7)
    axis.set_yticks(range(n_latent), [f"z{a}  R2 {r2[a]:.2f}" for a in range(n_latent)], fontsize=7)
    for a in range(n_latent):
        for b in range(x.shape[1]):
            axis.text(b, a, f"{corr[a, b]:.2f}", ha="center", va="center", fontsize=6, color=INK)
    figure.colorbar(image, ax=axis, label="correlation", shrink=0.8)
    figure.suptitle(title, fontsize=9, color=INK, x=0.01, ha="left")
    save_figure(figure, path)
    return r2


def field_values(network, synthetic: SyntheticData) -> tuple[np.ndarray, np.ndarray]:
    """The derivative of the simulated curves and the field of a Neural ODE at their values, in its own units.

    The units are those of the network: observables standardized with its scaling, time scaled to the data
    window. The first and the last sampling time are left out, where the finite difference is one-sided.

    Args:
        network: A `NeuralODE`, whose state is the observables.
        synthetic: The patients.

    Returns:
        Both as `(n_points, n_observables)`, `true` and `learned`.
    """
    start, end = network.time_range
    tau = jnp.asarray((synthetic.times - start) / (end - start))
    states = jax.vmap(jax.vmap(network.scale_out))(jnp.asarray(synthetic.y_clean))
    field_x = jax.vmap(network.field_inputs)(jnp.asarray(synthetic.x))
    true = np.gradient(np.asarray(states), np.asarray(tau), axis=1)
    learned = jax.vmap(lambda s, x: jax.vmap(lambda t, y: network._field(t, y, x))(tau, s))(states, field_x)
    n = states.shape[-1]
    return true[:, 1:-1].reshape(-1, n), np.asarray(learned)[:, 1:-1].reshape(-1, n)


#: what the figure of the field is: said in the figure itself, so that it is not read as a result
FIELD_CHECK_CAPTION = (
    "diagnostic: the learned field against the truth, for simulated data only, never a training target"
)


def plot_field_check(
    path: Path, true: np.ndarray, learned: np.ndarray, y_names: tuple[str, ...], title: str
) -> None:
    """The learned right-hand side against the derivative of the true curve, on the true states.

    A diagnostic, not a measure of the model: it checks the learned field against the truth, which exists
    for simulated data only, and the field is never trained on it (the training target is the curve).

    Both are in the units of the network (standardized observables, time scaled to the data window): the
    derivative of the simulated values by finite differences, and the field evaluated at the simulated
    value, which is what a Neural ODE has to learn. A point is a patient at a sampling time inside the window.

    Args:
        path: File of the figure.
        true: Derivatives of the simulated values `(n_points, n_observables)`.
        learned: The field at the simulated values, of the same shape.
        y_names: Names of the observables.
        title: Title of the figure.
    """
    for page, shown in enumerate(pages(len(y_names))):
        figure, axes = _grid(len(shown))
        for axis, k in zip(axes.flat, shown, strict=False):
            style_axis(axis)
            low, high = min(true[:, k].min(), learned[:, k].min()), max(true[:, k].max(), learned[:, k].max())
            axis.plot([low, high], [low, high], color=MUTED, linewidth=1.0)
            axis.scatter(true[:, k], learned[:, k], s=4, color=NETWORK, alpha=0.4, linewidths=0)
            axis.set_title(y_names[k], fontsize=8, color=INK, loc="left")
            axis.set_xlabel("derivative of the simulated curve", fontsize=7, color=INK)
        axes[0, 0].set_ylabel("learned field", fontsize=8, color=INK)
        figure.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
        figure.supxlabel(FIELD_CHECK_CAPTION, fontsize=7, color=MUTED)
        save_figure(figure, page_path(path, page))


MEASURES = (
    ("nrmse_truth", "RMSE / spread, measured points"),
    ("nrmse_curve", "RMSE / spread, curve"),
    ("skill_data", "skill against the noise floor"),
)


def plot_seed_spread(path: Path, runs: Sequence[Path], title: str) -> None:
    """A measure on the test patients for every final run: how much of a number is the seed.

    A page carries at most `PER_PAGE` observables on its axis, the others go to further pages
    (`page_path`), so that the name of every observable stays readable.

    Only the measures which some run holds are drawn: the skill against the noise floor is `nan` wherever
    the data carry no noise (there is no floor to beat), so in the regime `noise_free` the figure has the
    two panels of the error at the measured points and on the curve and no empty third one.

    Args:
        path: File of the figure; more observables than a page holds go to further pages.
        runs: Evaluated runs of one setting with different seeds (`metrics.json` with the test patients).
        title: Title of the figure.
    """
    records = [json.loads((run / "metrics.json").read_text())[TEST]["observables"] for run in runs]
    names = list(records[0])
    chosen = tuple(
        measure
        for measure in MEASURES
        if np.isfinite(
            np.asarray(
                [record[name].get(measure[0], np.nan) for record in records for name in names], dtype=float
            )
        ).any()
    )
    if not chosen:
        return
    for page, shown in enumerate(pages(len(names))):
        figure = Figure(figsize=(0.4 + max(3.2, 0.5 * len(shown)) * len(chosen), 2.8), layout="constrained")
        axes = figure.subplots(1, len(chosen), squeeze=False)[0]
        for axis, (key, label) in zip(axes, chosen, strict=True):
            style_axis(axis)
            for position, name in enumerate([names[k] for k in shown]):
                values = np.asarray([record[name].get(key, np.nan) for record in records], dtype=float)
                axis.scatter(
                    np.full(len(values), position), values, s=14, color=NETWORK, alpha=0.7, linewidths=0
                )
                axis.plot(
                    [position - 0.25, position + 0.25], [nan_mean(values)] * 2, color=MECHANISTIC, linewidth=2
                )
            labels = [names[k] for k in shown]
            axis.set_xticks(range(len(labels)), labels, fontsize=7, rotation=45, ha="right")
            axis.set_title(label, fontsize=8, color=INK, loc="left")
        figure.suptitle(f"{title}, {len(runs)} runs", fontsize=10, color=INK, x=0.01, ha="left")
        save_figure(figure, page_path(path, page))


def plot_violations(
    path: Path,
    synthetic: SyntheticData,
    prediction: np.ndarray,
    found: Sequence,
    terms,
    max_shown: int,
    title: str,
    tolerance: float | None = None,
) -> bool:
    """The test trajectories which break a rule, against the truth: nothing is drawn if none does.

    A panel is one patient and one rule: the weighted sum of the amounts against the dose for the mass
    balance, the observable against its truth for the others. Both curves are drawn over each other
    (`draw_comparison_curves`), because a violation is usually small against the value and would
    otherwise be hidden by the curve it breaks away from. A panel of the mass balance shows the band
    which the balance may stay in, so that the size of the violation is read from the figure.

    Args:
        path: The file.
        synthetic: The test patients.
        prediction: The predictions of the shape of `synthetic.y`.
        found: The violations (`surrogates.violations`), the worst first; the first `max_shown` are drawn.
        terms: The mass balance of the patients (`surrogates.balance_terms`), or `None`.
        max_shown: How many violations are drawn at most.
        title: Title of the figure.
        tolerance: The share of the dose which the mass balance may differ by, which is drawn as a band;
            without it no band is drawn.

    Returns:
        Whether a figure was written, which is whether there was a violation.
    """
    if not found:
        return False
    shown = list(found[:max_shown])
    figure, axes = _grid(len(shown))
    handles: list = []
    for axis, violation in zip(axes.flat, shown, strict=False):
        style_axis(axis)
        row = violation.row
        if violation.kind == "mass_balance":
            hat, truth = terms.amount(prediction)[row], terms.amount(synthetic.y_clean)[row]
            total = terms.total[row]
            axis.axhline(total, color=MUTED, linewidth=1.0, label="dose")
            if tolerance is not None:
                axis.axhspan(
                    total * (1 - tolerance),
                    total * (1 + tolerance),
                    color=TOLERANCE,
                    alpha=0.5,
                    linewidth=0,
                    label=f"tolerance, +- {tolerance:.1%} of the dose",
                )
            label = "mass balance"
        else:
            k = synthetic.y_names.index(violation.observable)
            hat, truth = prediction[row, :, k], synthetic.y_clean[row, :, k]
            label = f"{violation.observable}, {violation.kind.replace('_', ' ')}"
        drawn = draw_comparison_curves(axis, synthetic.times, truth, synthetic.times, hat)
        handles = handles or [handle for handle in drawn if handle is not None]
        axis.set_title(f"patient {row}: {label}", fontsize=8, color=INK, loc="left")
        axis.set_xlabel("time", fontsize=8, color=INK)
    axes[0, 0].legend(
        [*axes[0, 0].get_legend_handles_labels()[0], *handles],
        [*axes[0, 0].get_legend_handles_labels()[1], "truth", "model"],
        fontsize=7,
        frameon=False,
        labelcolor=INK,
    )
    count = f"{len(shown)} of {len(found)}" if len(found) > len(shown) else str(len(found))
    kinds = Counter(violation.kind.replace("_", " ") for violation in found)
    split = ", ".join(f"{number} {kind}" for kind, number in sorted(kinds.items()))
    figure.suptitle(
        f"{title}: {count} violations ({split}), the worst first",
        fontsize=10,
        color=INK,
        x=0.01,
        ha="left",
    )
    save_figure(figure, path)
    return True


def plot_structure_diagnostics(
    path: Path,
    synthetic: SyntheticData,
    prediction: np.ndarray,
    terms,
    tolerance: float,
    nonnegative: Sequence[str],
    title: str,
) -> bool:
    """What the structure of the prediction does over all test patients, not only over those which break it.

    The left panel is the mass balance: the difference of the weighted sum of the amounts from the total,
    as a share of it, over the time, one line per test patient, coloured by the total (the dose), with the
    band it may stay in. It shows whether a violation is one patient or the whole population, and whether
    it grows with the time or with the dose. The right panel is the early times of the observable with the
    most negative predictions, where a model which starts at zero overshoots below it; its count says in
    how many patients it happens.

    A panel which has nothing to show is left out, and a figure with neither panel is not written: a
    model whose structure holds has no figure here, as it has no `violations.png`.

    Args:
        path: The file.
        synthetic: The test patients.
        prediction: The predictions of the shape of `synthetic.y`.
        terms: The mass balance of the patients (`surrogates.balance_terms`), or `None`.
        tolerance: The share of the total which the balance may differ by.
        nonnegative: The observables which cannot be negative.
        title: Title of the figure.

    Returns:
        Whether a figure was written.
    """
    negatives = {
        name: int(np.sum(np.any(prediction[..., synthetic.y_names.index(name)] < 0, axis=1)))
        for name in nonnegative
        if name in synthetic.y_names
    }
    worst = max(negatives, key=lambda name: negatives[name], default=None)
    if worst is not None and negatives[worst] == 0:
        worst = None
    if terms is None and worst is None:
        return False
    panels = int(terms is not None) + int(worst is not None)
    figure = Figure(figsize=(5.4 * panels + 0.6, 4.0), layout="constrained")
    axes = figure.subplots(1, panels, squeeze=False)[0]
    index = 0
    if terms is not None:
        axis = axes[index]
        index += 1
        style_axis(axis)
        total = terms.total
        relative = 100 * (terms.amount(prediction) - total[:, None]) / total[:, None]
        # the smallest totals are drawn last: a small dose has the largest relative error and would be
        # covered by the many curves of the larger ones
        order = np.argsort(-total)
        colors = LogNorm(vmin=float(total.min()), vmax=float(total.max()))
        mapping = ScalarMappable(norm=colors, cmap="viridis")
        for row in order:
            axis.plot(
                synthetic.times, relative[row], color=mapping.to_rgba(total[row]), linewidth=0.9, alpha=0.8
            )
        axis.axhspan(
            -100 * tolerance, 100 * tolerance, color=TOLERANCE, alpha=0.5, linewidth=0, label="tolerance"
        )
        for sign in (-1, 1):
            axis.axhline(sign * 100 * tolerance, color=LIMIT, linestyle="--", linewidth=1.1)
        figure.colorbar(mapping, ax=axis, label="total of the balance (the dose)")
        axis.set_xlabel("time", fontsize=8, color=INK)
        axis.set_ylabel("deviation from the mass balance [% of the total]", fontsize=8, color=INK)
        broken = int(np.sum(np.max(np.abs(relative), axis=1) > 100 * tolerance))
        axis.set_title(
            f"mass balance of all {len(total)} test patients, {broken} outside the tolerance",
            fontsize=8,
            color=INK,
            loc="left",
        )
        axis.legend(fontsize=7, frameon=False, labelcolor=INK)
    if worst is not None:
        axis = axes[index]
        style_axis(axis)
        k = synthetic.y_names.index(worst)
        values = prediction[..., k]
        # the early times, where a curve which starts at zero overshoots below it, or the whole window
        # if the negative values are elsewhere
        negative_times = synthetic.times[np.any(values < 0, axis=0)]
        start, end = synthetic.times[0], synthetic.times[-1]
        limit = max(start + EARLY_SHARE * (end - start), float(negative_times.max()))
        early = synthetic.times <= limit
        for row in range(len(values)):
            axis.plot(synthetic.times[early], values[row][early], color=NETWORK, linewidth=0.9, alpha=0.5)
        axis.axhspan(
            min(float(values[:, early].min()) * 1.05, -1e-12),
            0.0,
            color=LIMIT,
            alpha=0.12,
            linewidth=0,
            label="negative, which this observable cannot be",
        )
        axis.axhline(0.0, color=LIMIT, linestyle="--", linewidth=1.1)
        axis.set_xlabel("time", fontsize=8, color=INK)
        axis.set_ylabel(worst, fontsize=8, color=INK)
        axis.set_title(
            f"{worst} below zero in {negatives[worst]} of {len(values)} test patients",
            fontsize=8,
            color=INK,
            loc="left",
        )
        axis.legend(fontsize=7, frameon=False, labelcolor=INK)
    figure.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    save_figure(figure, path)
    return True


def plot_speed_accuracy(path: Path, points: dict[str, tuple[float, float]], title: str) -> None:
    """The time of a prediction per patient against the error against the truth, A and a surrogate.

    Args:
        path: The file.
        points: For each model its `(seconds per patient, normalized RMSE against the truth)`; `nan` for
            an error which is not known (no fit of the mechanistic model is at hand), which draws a
            vertical line of its time only.
        title: Title of the figure.
    """
    figure = Figure(figsize=(4.6, 3.6), layout="constrained")
    axis = figure.subplots()
    style_axis(axis)
    for (name, (seconds, error)), color in zip(points.items(), (MECHANISTIC, NETWORK), strict=False):
        if np.isfinite(error):
            axis.scatter([1000 * seconds], [error], color=color, s=48, zorder=3, label=name)
        else:
            axis.axvline(
                1000 * seconds, color=color, linestyle="--", linewidth=1.4, label=f"{name}, time only"
            )
    axis.set_xscale("log")
    axis.set_xlabel("prediction time per patient [ms], after the compilation", fontsize=8, color=INK)
    axis.set_ylabel("normalized RMSE against the truth (mean of the observables)", fontsize=8, color=INK)
    axis.legend(fontsize=7, frameon=False, labelcolor=INK)
    figure.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    save_figure(figure, path)
