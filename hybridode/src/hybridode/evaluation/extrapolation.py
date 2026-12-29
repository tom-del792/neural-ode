"""Beyond what was trained: the error after the sampling window, and the figures of both extrapolations.

The measures of the horizon belong to the evaluation of one run (`extrapolation_metrics`, called by
`evaluate`). The two figures are of the report: they hold every final run at once, ask the models for
predictions on times and inputs which no run has stored, and simulate the mechanistic model again for the
truth of them, as `ensemble.evaluate_ensemble` does for the intervals of the deep ensemble.
"""

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from sbml2jax.model import JaxModel

from hybridode.data.config import DataConfig
from hybridode.data.dataset import TEST, TRAIN, SyntheticData
from hybridode.data.io import reference_scale
from hybridode.data.simulate import simulate_data
from hybridode.evaluation.figures import COLORS, extreme_rows
from hybridode.evaluation.protocol import Protocol, read_protocol
from hybridode.setup.blocks.metrics import nrmse, rmse
from hybridode.setup.blocks.plotting import (
    BEYOND,
    INK,
    LIMIT,
    MUTED,
    NETWORK,
    TOLERANCE,
    draw_comparison_curves,
    page_path,
    pages,
    save_figure,
    shade_beyond,
    style_axis,
)
from hybridode.setup.io.load import load, load_model
from hybridode.setup.variants import REGISTRY
from hybridode.setup.variants.a_mechanistic import case_model

#: a bottom panel names its observables where there are at most this many; with more the names would be
#: a legend of their own
LEGEND_LINES = 8
#: how many values of the input the error over its range is measured at
SCAN_POINTS = 25
#: the colour of the trajectory of the value far outside the training range, beside the blue of the model
FAR = "#8a5cc2"


def extrapolation_times(data: DataConfig, protocol: Protocol) -> np.ndarray:
    """The times beyond the sampling window at which the error is measured.

    They are equally spaced and end at `[extrapolation] stop` of the data file, by default the window
    length times the factor of the protocol beyond the last sampling time.
    """
    start, end = data.times[0], data.times[-1]
    stop = data.extrapolation_stop
    stop = end + protocol.layer2.extrapolation_factor * (end - start) if stop is None else stop
    return np.linspace(end, stop, protocol.layer2.extrapolation_points + 1)[1:]


def extrapolation_metrics(
    network: object,
    data: DataConfig,
    model: JaxModel | None,
    part: SyntheticData,
    scale: np.ndarray,
    protocol: Protocol,
) -> dict[str, dict[str, float]]:
    """The error of the prediction beyond the sampling window against the truth, per observable.

    The model predicts the window and the horizon in one go (an ODE is integrated through the window),
    the truth is the simulation of the mechanistic model on the same times; only the times beyond
    the window count.

    Args:
        network: The predictor, `predict(times, x)` and `output`.
        data: The data configuration; its `[extrapolation] stop` sets the end of the horizon.
        model: The mechanistic model which generated the data; without it there is no truth to compare to.
        part: The patients, one part of the split.
        scale: The spread of the population of each observable, which the normalized error relates to.
        protocol: The horizon.

    Returns:
        `rmse_extrap` and `nrmse_extrap` of every observable of the synthetic data, `nan` for a variant which
        cannot extrapolate (`VariantSpec.can_extrapolate`) and where the model file is missing.
    """
    nothing = {"rmse_extrap": float("nan"), "nrmse_extrap": float("nan")}
    if model is None or not REGISTRY[network.output].can_extrapolate:
        return {name: dict(nothing) for name in part.y_names}
    beyond = extrapolation_times(data, protocol)
    times = np.concatenate([part.times, beyond])
    truth = simulate_data(model, dataclasses.replace(data, times=tuple(float(t) for t in times)), part.x)
    columns = [data.observable_names.index(name) for name in part.y_names]
    prediction = np.asarray(network.predict(jnp.asarray(times), jnp.asarray(part.x)))
    window = len(part.times)
    result = {}
    for k, column in enumerate(columns):
        error = prediction[:, window:, k], truth[:, window:, column]
        result[part.y_names[k]] = {
            "rmse_extrap": rmse(*error),
            "nrmse_extrap": nrmse(error[0], error[1], scale[k]),
        }
    return result


def _columns(data: DataConfig, names: tuple[str, ...]) -> list[int]:
    """The columns of a simulation of every observable of the data file for some of them."""
    return [data.observable_names.index(name) for name in names]


def _members(final_runs: Sequence[Path]) -> tuple[DataConfig, SyntheticData, dict, list]:
    """The data, the patients, the record of the first run and the predictor of every final run.

    The first run brings the dataset with it; the models of the other seeds are rebuilt from their own
    files alone (`load_model`), which needs no second reading of the data.
    """
    data, _, synthetic, first = load(Path(final_runs[0]))
    record = json.loads((Path(final_runs[0]) / "run.json").read_text())
    others = [load_model(Path(run))[2].predictor for run in final_runs[1:]]
    return data, synthetic, record, [first.predictor, *others]


def _predict(networks: Sequence, times: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The prediction of every member `(n_members, n_subjects, n_times, n_observables)`."""
    at, rows = jnp.asarray(times), jnp.asarray(x)
    return np.asarray([np.asarray(network.predict(at, rows)) for network in networks])


def _nrmse_over_time(prediction: np.ndarray, truth: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """The normalized error at every time over the patients, `(n_times, n_observables)`."""
    return np.sqrt(np.mean((prediction - truth) ** 2, axis=0)) / scale


def _band(axis, times: np.ndarray, members: np.ndarray, color: str = NETWORK):
    """The range of the members of the ensemble around their mean, where there is more than one."""
    if len(members) <= 1:
        return None
    return axis.fill_between(
        times, members.min(axis=0), members.max(axis=0), color=color, alpha=0.18, linewidth=0
    )


def plot_extrapolation_diagnostics(
    final_runs: Sequence[Path],
    time_path: Path,
    state_path: Path,
    protocol: Protocol | None = None,
) -> list[Path]:
    """The figures of what the final runs do outside what they were trained on, over all their seeds.

    Two figures, both against the mechanistic model which generated the data, so neither is written
    without its file:

    - `time_path`: beyond the sampling window. The trained window and the horizon behind it in one panel
      per observable and three test patients, and below them the normalized error at every time. Only a
      variant which predicts times after the last sampling time has it (`VariantSpec.can_extrapolate`).
    - `state_path`: beyond the inputs which were trained. The first input which varies between the
      patients is taken below, inside and above its training range, with the error over a dense grid of
      it and a projection of the state space which shows where a trajectory leaves the manifold the
      training visited. Every variant has it, also one which cannot extrapolate in time: the curves stay
      inside the window.

    This is the figure of the report, not of a run: it loads the model of every final run and simulates
    the truth again, which is why `reporting.summary_report.write_report` can leave it out.

    Args:
        final_runs: The final runs of one setting with fresh seeds, the first of which has the dataset.
        time_path: The file of the extrapolation in time.
        state_path: The file of the extrapolation in the state and the inputs.
        protocol: The horizon and the thresholds; by default the file of the repository.

    Returns:
        The files which were written, in this order; none where the model file is missing.
    """
    protocol = read_protocol() if protocol is None else protocol
    data, synthetic, record, networks = _members(final_runs)
    model = case_model(data, record)
    if model is None:
        return []
    test, train = synthetic.subset(TEST), synthetic.subset(TRAIN)
    scale = reference_scale(data)
    written = []
    if REGISTRY[record["variant"]].can_extrapolate:
        written += _plot_time(time_path, data, model, test, networks, scale, protocol, record["variant"])
    written += _plot_state_and_dose(
        state_path, data, model, test, train, networks, scale, protocol, record["variant"]
    )
    return written


def _plot_time(
    path: Path,
    data: DataConfig,
    model: JaxModel,
    test: SyntheticData,
    networks: Sequence,
    scale: np.ndarray,
    protocol: Protocol,
    variant: str,
) -> list[Path]:
    """Trajectories and error over the window and the horizon behind it, for every observable."""
    beyond = extrapolation_times(data, protocol)
    times = np.concatenate([test.times, beyond])
    window_end = float(test.times[-1])
    truth = simulate_data(model, dataclasses.replace(data, times=tuple(map(float, times))), test.x)
    truth = truth[..., _columns(data, test.y_names)]
    members = _predict(networks, times, test.x)
    mean = members.mean(axis=0)
    rows = extreme_rows(test, members[0][:, : len(test.times)], scale)
    errors = np.asarray([_nrmse_over_time(one, truth, scale) for one in members])
    written = []
    for page, shown in enumerate(pages(len(test.y_names))):
        # the handles belong to the figure of this page, so each page names its elements anew
        legend: list = []
        figure = Figure(figsize=(4.2 * len(rows) + 0.6, 2.0 * len(shown) + 3.0), layout="constrained")
        grid = figure.add_gridspec(len(shown) + 1, len(rows))
        for j, row in enumerate(rows):
            inputs = ", ".join(
                f"{name} {value:.3g}" for name, value in zip(test.x_names, test.x[row], strict=True)
            )
            for i, k in enumerate(shown):
                axis = figure.add_subplot(grid[i, j])
                style_axis(axis)
                spread = _band(axis, times, members[:, row, :, k])
                drawn = draw_comparison_curves(axis, times, truth[row, :, k], times, mean[row, :, k])
                shade_beyond(axis, window_end)
                if not legend:
                    legend = _trajectory_legend(drawn, spread, window_end)
                if i == 0:
                    axis.set_title(f"patient {row}\n{inputs}", fontsize=7, color=INK, loc="left")
                if j == 0:
                    axis.set_ylabel(test.y_names[k], fontsize=8, color=INK)
        bottom = figure.add_subplot(grid[-1, :])
        style_axis(bottom)
        for position, k in enumerate(shown):
            color = COLORS[position % len(COLORS)]
            bottom.plot(times, errors.mean(axis=0)[:, k], color=color, linewidth=1.4, label=test.y_names[k])
            _band(bottom, times, errors[:, :, k], color)
        bottom.set_yscale("log")
        # the first time is the initial value, which an ODE meets exactly: its error is zero and would
        # pull the logarithmic axis down by decades
        later = errors[:, 1:, :][..., list(shown)]
        positive = later[later > 0]
        if positive.size:
            bottom.set_ylim(float(positive.min()) / 2, float(later.max()) * 2)
        shade_beyond(bottom, window_end)
        bottom.set_xlabel(
            f"time (the window is up to {window_end:g}, the horizon behind it)", fontsize=8, color=INK
        )
        bottom.set_ylabel("normalized RMSE over the test patients", fontsize=8, color=INK)
        if len(shown) <= LEGEND_LINES:
            bottom.legend(fontsize=7, frameon=False, labelcolor=INK, ncols=min(len(shown), 4))
        figure.legend(
            [handle for handle, _ in legend],
            [label for _, label in legend],
            loc="outside lower center",
            ncols=len(legend),
            frameon=False,
            fontsize=7.5,
            labelcolor=INK,
        )
        figure.suptitle(
            f"{data.name}, {variant}: beyond the sampling window, {len(networks)} seeds",
            fontsize=10,
            color=INK,
            x=0.01,
            ha="left",
        )
        target = page_path(path, page)
        save_figure(figure, target)
        written.append(target)
    return written


def _trajectory_legend(drawn: tuple, spread, window_end: float) -> list:
    """The elements of a panel of trajectories, named once for the whole figure."""
    truth, model = drawn
    handles = [
        (truth, "mechanistic truth"),
        (model, f"model ({'ensemble mean' if spread is not None else 'single run'})"),
        (spread, "seed spread"),
        (Patch(color=BEYOND), f"beyond the window (t > {window_end:g})"),
    ]
    return [(handle, label) for handle, label in handles if handle is not None]


def _varying_input(train: SyntheticData) -> int | None:
    """The first input which differs between the training patients, the one the scan varies."""
    for column in range(train.x.shape[1]):
        if float(np.std(train.x[:, column])) > 0:
            return column
    return None


def _scan_rows(train: SyntheticData, column: int, values: Sequence[float]) -> np.ndarray:
    """The inputs of the scan: one row per value, the other inputs at their training median."""
    rows = np.tile(np.median(train.x, axis=0), (len(values), 1))
    rows[:, column] = values
    return rows


def _panel_values(low: float, high: float, middle: float) -> list[tuple[float, str]]:
    """The values of the input which the panels show, with what each one is: inside or outside training."""
    values = [(middle, f"inside the training range [{low:.3g}, {high:.3g}]")]
    if low > 0:
        values.insert(0, (0.25 * low, "below the training range"))
    return [*values, (1.5 * high, "above the training range"), (2.0 * high, "far above it")]


def _projection(test: SyntheticData, data: DataConfig) -> tuple[int, int] | None:
    """Two observables for the projection of the state space: an amount which accumulates and a second one.

    The first choice is a cumulative observable against the one with the largest range, which is the
    plane a trajectory leaves when the model keeps accumulating; without one the two observables with
    the largest range are taken.
    """
    if len(test.y_names) < 2:
        return None
    ranges = np.ptp(test.y_clean.reshape(-1, len(test.y_names)), axis=0)
    order = list(np.argsort(-ranges))
    cumulative = [
        k
        for k, name in enumerate(test.y_names)
        if name in data.observables and data.observables[name].cumulative
    ]
    first = cumulative[0] if cumulative else order[0]
    second = next(k for k in order if k != first)
    return first, second


def _plot_state_and_dose(
    path: Path,
    data: DataConfig,
    model: JaxModel,
    test: SyntheticData,
    train: SyntheticData,
    networks: Sequence,
    scale: np.ndarray,
    protocol: Protocol,
    variant: str,
) -> list[Path]:
    """Trajectories at inputs below, inside and above the training range, the error over it and the states."""
    column = _varying_input(train)
    if column is None:
        return []
    name = train.x_names[column]
    low, high = float(train.x[:, column].min()), float(train.x[:, column].max())
    middle = float(np.median(train.x[:, column]))
    panels = _panel_values(low, high, middle)
    times = test.times
    window = dataclasses.replace(data, times=tuple(map(float, times)))
    columns = _columns(data, test.y_names)
    n_observables = len(test.y_names)
    rows = _scan_rows(train, column, [value for value, _ in panels])
    truth = simulate_data(model, window, rows)[..., columns]
    members = _predict(networks, times, rows)
    mean = members.mean(axis=0)
    # the error over a dense grid of the input, from well below the training range to well above it;
    # an input which the network reads as a logarithm is drawn on a logarithmic axis, where equal steps
    # would leave the decade below the training range without a single point
    start = 0.2 * low if low > 0 else low
    logarithmic = test.log_x[column] and start > 0
    space = np.geomspace if logarithmic else np.linspace
    grid = space(start, 2.4 * high, SCAN_POINTS)
    grid_rows = _scan_rows(train, column, grid)
    grid_truth = simulate_data(model, window, grid_rows)[..., columns]
    grid_members = _predict(networks, times, grid_rows)
    grid_error = np.asarray(
        [
            [
                [nrmse(one[point, :, k], grid_truth[point, :, k], scale[k]) for k in range(n_observables)]
                for point in range(len(grid))
            ]
            for one in grid_members
        ]
    )
    written = []
    for page, shown in enumerate(pages(len(test.y_names))):
        figure = Figure(figsize=(3.4 * len(panels) + 0.6, 2.0 * len(shown) + 4.2), layout="constrained")
        half = max(1, len(panels) // 2)
        grid_spec = figure.add_gridspec(len(shown) + 2, len(panels))
        for j, (value, what) in enumerate(panels):
            for i, k in enumerate(shown):
                axis = figure.add_subplot(grid_spec[i, j])
                style_axis(axis)
                _band(axis, times, members[:, j, :, k])
                draw_comparison_curves(axis, times, truth[j, :, k], times, mean[j, :, k])
                if i == 0:
                    outside = "" if "inside" in what else " (outside)"
                    axis.set_title(f"{name} {value:.3g}{outside}\n{what}", fontsize=7, color=INK, loc="left")
                if j == 0:
                    axis.set_ylabel(test.y_names[k], fontsize=8, color=INK)
                if i == len(shown) - 1:
                    axis.set_xlabel("time", fontsize=8, color=INK)
        error = figure.add_subplot(grid_spec[-2:, :half])
        style_axis(error)
        for position, k in enumerate(shown):
            error.plot(
                grid,
                grid_error.mean(axis=0)[:, k],
                color=COLORS[position % len(COLORS)],
                linewidth=1.4,
                label=test.y_names[k],
            )
        error.axvspan(low, high, color=TOLERANCE, alpha=0.6, linewidth=0, label="training range")
        error.axhline(
            protocol.claims.reproduction_nrmse,
            color=LIMIT,
            linestyle=":",
            linewidth=1.2,
            label=f"claim: {protocol.claims.reproduction_nrmse:g}",
        )
        error.set_yscale("log")
        if logarithmic:
            error.set_xscale("log")
        error.set_xlabel(name, fontsize=8, color=INK)
        error.set_ylabel("normalized RMSE inside the window", fontsize=8, color=INK)
        error.set_title("error over the range of the input", fontsize=8, color=INK, loc="left")
        if len(shown) <= LEGEND_LINES:
            error.legend(fontsize=7, frameon=False, labelcolor=INK, ncols=2)
        pair = _projection(test, data)
        if pair is not None:
            _plot_projection(figure.add_subplot(grid_spec[-2:, half:]), test, truth, mean, pair, panels)
        figure.suptitle(
            f"{data.name}, {variant}: beyond the inputs which were trained, {len(networks)} seeds",
            fontsize=10,
            color=INK,
            x=0.01,
            ha="left",
        )
        target = page_path(path, page)
        save_figure(figure, target)
        written.append(target)
    return written


def _plot_projection(
    axis,
    test: SyntheticData,
    truth: np.ndarray,
    mean: np.ndarray,
    pair: tuple[int, int],
    panels: Sequence[tuple[float, str]],
) -> None:
    """The plane of two observables: where the trajectories of the training lie and where the far one goes."""
    style_axis(axis)
    a, b = pair
    cloud = test.y_clean.reshape(-1, len(test.y_names))
    axis.scatter(cloud[:, a], cloud[:, b], s=4, color=MUTED, alpha=0.25, linewidths=0, label="test patients")
    inside = next(j for j, (_, what) in enumerate(panels) if "inside" in what)
    far = len(panels) - 1
    for j, label, truth_color, model_color in (
        (inside, "inside the training range", INK, NETWORK),
        (far, "far above it", LIMIT, FAR),
    ):
        axis.plot(
            mean[j, :, a], mean[j, :, b], color=model_color, linewidth=2.6, alpha=0.5, label=f"model, {label}"
        )
        axis.plot(
            truth[j, :, a],
            truth[j, :, b],
            color=truth_color,
            linestyle="--",
            linewidth=1.3,
            label=f"truth, {label}",
        )
    axis.set_xlabel(test.y_names[a], fontsize=8, color=INK)
    axis.set_ylabel(test.y_names[b], fontsize=8, color=INK)
    axis.set_title("state space: where a trajectory leaves what was seen", fontsize=8, color=INK, loc="left")
    axis.legend(fontsize=6, frameon=False, labelcolor=INK)
