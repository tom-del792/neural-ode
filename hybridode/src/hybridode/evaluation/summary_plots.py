"""The figures over the final runs together: what the seeds say, from their numbers alone.

Every figure here is drawn from the metrics of the runs (`evaluation.summary.summarize`, `metrics.json`)
and from the protocol, never from a model: the error on the parts of the split, the error of every seed,
the error on the three domains and the checks of the solver and of the intervals against the thresholds
of the claims. The figures which need the models themselves are those of the extrapolation
(`evaluation.extrapolation`); `reporting` draws nothing and only puts the finished files into a report.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from hybridode.data.dataset import TEST, TRAIN, VALID
from hybridode.evaluation.protocol import Protocol
from hybridode.setup.blocks.metrics import nan_mean
from hybridode.setup.blocks.plotting import (
    INK,
    LIMIT,
    MECHANISTIC,
    MUTED,
    NETWORK,
    TOLERANCE,
    page_path,
    pages,
    save_figure,
    style_axis,
)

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


MEASURE = "nrmse_truth"
#: panels per row, so that a page of 20 observables is four rows of five and stays readable
COLUMNS = 5


def plot_splits(path: Path, summary: dict, title: str = "") -> None:
    """The normalized error against the truth on the training, validation and test patients.

    A point is the mean over the final runs and its bar the standard deviation over them. The training
    and validation patients are optimistic, because the setting was chosen on them, so a test error
    above them is the cost of that choice and a spread which is large against the gap says that the
    seeds, not the choice, decide.

    Every observable has a panel of its own, however many there are: a page holds at most `PER_PAGE` of
    them in rows of `COLUMNS`, the others go to further pages (`page_path`), so that a panel of a vector of
    56 observables is as large as a panel of two.

    Args:
        path: The file to write; more observables than a page holds go to further pages.
        summary: The result of `evaluation.summary.summarize`.
        title: Title of the figure.
    """
    names = list(summary["observables"])
    for page, shown in enumerate(pages(len(names))):
        columns = min(len(shown), COLUMNS)
        rows = -(-len(shown) // columns)
        figure = Figure(figsize=(2.6 * columns + 0.6, 3.2 * rows), layout="constrained")
        axes = figure.subplots(rows, columns, squeeze=False)
        for axis in axes.flat[len(shown) :]:
            axis.set_visible(False)
        for axis, name in zip(axes.flat, [names[k] for k in shown], strict=False):
            style_axis(axis)
            entries = [
                summary["evaluation"].get(f"{part}.observables.{name}.{MEASURE}")
                if part != TEST
                else summary["observables"][name].get(MEASURE)
                for part in (TRAIN, VALID, TEST)
            ]
            for k, entry in enumerate(entries):
                if entry is None or entry["mean"] != entry["mean"]:
                    continue
                color = NETWORK if k == 2 else MUTED
                axis.errorbar(
                    k, entry["mean"], yerr=entry["std"], color=color, marker="o", markersize=5, capsize=3
                )
            axis.set_xticks(
                range(3), ["train\n(optimistic)", "valid\n(optimistic)", "test"], fontsize=7, color=INK
            )
            axis.set_xlim(-0.5, 2.5)
            axis.set_title(name, fontsize=9, color=INK, loc="left")
        for axis in axes[:, 0]:
            axis.set_ylabel("normalized RMSE against the truth", fontsize=8, color=INK)
        heading = title or "error on the parts of the split"
        figure.suptitle(heading, fontsize=10, color=INK, x=0.02, ha="left")
        save_figure(figure, page_path(path, page))


#: the three domains of the error against the truth, by the measure which holds each one
DOMAINS = (
    ("nrmse_truth", "M: the measured points", NETWORK),
    ("nrmse_curve", "D: the curve between them", "#2e9d6a"),
    ("nrmse_extrap", "E: beyond the window", MECHANISTIC),
)


def plot_domain_comparison(path: Path, summary: dict, limit: float, title: str = "") -> None:
    """The normalized error of every observable on the three domains beside each other.

    A bar is the mean over the final runs and a point one run. The three domains answer three different
    questions with one measure: the points which were measured, the curve between them, which says
    whether the model interpolates, and the horizon behind the window, which says whether it
    extrapolates. A variant which cannot extrapolate has no third bar.

    Args:
        path: The file; more observables than a page holds go to further pages.
        summary: The result of `evaluation.summary.summarize`.
        limit: The error a surrogate has to stay below to reproduce the mechanistic model
            (`protocol.claims.reproduction_nrmse`), drawn as a line.
        title: Title of the figure.
    """
    names = list(summary["observables"])
    drawn = [
        (key, label, color)
        for key, label, color in DOMAINS
        if any(_finite(summary["observables"][name].get(key)) for name in names)
    ]
    if not drawn:
        return
    for page, shown in enumerate(pages(len(names))):
        figure = Figure(figsize=(1.0 + max(5.4, 0.9 * len(shown)), 4.0), layout="constrained")
        axis = figure.subplots()
        style_axis(axis)
        width = 0.8 / len(drawn)
        for offset, (key, label, color) in enumerate(drawn):
            places = np.arange(len(shown)) + (offset - (len(drawn) - 1) / 2) * width
            entries = [summary["observables"][names[k]].get(key) for k in shown]
            axis.bar(
                places,
                [entry["mean"] if _finite(entry) else 0.0 for entry in entries],
                width=width * 0.9,
                color=color,
                alpha=0.55,
                label=label,
            )
            for place, entry in zip(places, entries, strict=True):
                values = [value for value in (entry or {}).get("values", []) if value == value]
                axis.scatter([place] * len(values), values, s=12, color=color, zorder=3, linewidths=0)
        axis.axhline(limit, color=LIMIT, linestyle="--", linewidth=1.2, label=f"claim: {limit:g}")
        axis.set_yscale("log")
        axis.set_xticks(range(len(shown)), [names[k] for k in shown], fontsize=7, rotation=45, ha="right")
        axis.set_ylabel("normalized RMSE against the truth", fontsize=8, color=INK)
        figure.legend(
            loc="outside lower center", ncols=len(drawn) + 1, frameon=False, fontsize=7, labelcolor=INK
        )
        figure.suptitle(
            title or "error of every observable on the three domains",
            fontsize=10,
            color=INK,
            x=0.01,
            ha="left",
        )
        save_figure(figure, page_path(path, page))


def _finite(entry: dict | None) -> bool:
    """Whether a spread of `summarize` holds a number."""
    return entry is not None and entry["mean"] == entry["mean"]


def _solver_swap(axis, summary: dict, names: list[str]) -> bool:
    """The error of the trained solver against the one of the swap, per observable."""
    keys = [
        (
            name,
            f"solver.solver_swap.nrmse_truth.{name}.trained",
            f"solver.solver_swap.nrmse_truth.{name}.swapped",
        )
        for name in names
    ]
    present = [(name, a, b) for name, a, b in keys if _finite(summary["evaluation"].get(a))]
    if not present:
        return False
    for offset, (key, label, color) in enumerate(
        ((1, "trained solver", NETWORK), (2, "second solver", MECHANISTIC))
    ):
        places = np.arange(len(present)) + (offset - 0.5) * 0.4
        entries = [summary["evaluation"][entry[key]] for entry in present]
        axis.bar(
            places,
            [entry["mean"] for entry in entries],
            width=0.36,
            color=color,
            alpha=0.55,
            label=label,
        )
        for place, entry in zip(places, entries, strict=True):
            axis.scatter([place] * len(entry["values"]), entry["values"], s=10, color=color, zorder=3)
    axis.set_xticks(
        range(len(present)), [name for name, _, _ in present], fontsize=7, rotation=45, ha="right"
    )
    axis.set_ylabel("normalized RMSE against the truth", fontsize=8, color=INK)
    axis.set_title("the same model with another solver of the same order", fontsize=8, color=INK, loc="left")
    axis.legend(fontsize=7, frameon=False, labelcolor=INK)
    return True


def _numerical_error(axis, summary: dict, limit: float) -> bool:
    """How much the prediction changes at tolerances which are ten times stricter."""
    rows = (
        ("e_num", "RMS change"),
        ("e_num_max_patient", "worst patient"),
        ("max_difference", "largest point"),
    )
    present = [
        (label, summary["evaluation"][f"solver.numerical_error.{key}"])
        for key, label in rows
        if _finite(summary["evaluation"].get(f"solver.numerical_error.{key}"))
    ]
    if not present:
        return False
    places = np.arange(len(present))
    axis.bar(places, [entry["mean"] for _, entry in present], width=0.5, color=NETWORK, alpha=0.55)
    for place, (_, entry) in zip(places, present, strict=True):
        axis.scatter([place] * len(entry["values"]), entry["values"], s=12, color=NETWORK, zorder=3)
    axis.axhline(limit, color=LIMIT, linestyle="--", linewidth=1.2, label=f"claim: {limit:g}")
    axis.set_yscale("log")
    axis.set_xticks(places, [label for label, _ in present], fontsize=7)
    axis.set_ylabel("change in units of the scale", fontsize=8, color=INK)
    axis.set_title("ten times stricter tolerances", fontsize=8, color=INK, loc="left")
    axis.legend(fontsize=7, frameon=False, labelcolor=INK)
    return True


def _calibration_gap(axis, summary: dict, levels: Sequence[float], tolerance: float) -> bool:
    """How far the share of the measurements inside an interval is from the probability of the interval."""
    sources = [
        (source, color, style)
        for source, color, style in (
            ("measurement", NETWORK, "-"),
            ("measurement + parameter", MECHANISTIC, "--"),
        )
        if any(
            _finite(summary["evaluation"].get(f"uncertainty.{source}.pooled.coverage.{level}"))
            for level in levels
        )
    ]
    if not sources:
        return False
    for source, color, style in sources:
        gaps = [
            summary["evaluation"][f"uncertainty.{source}.pooled.coverage.{level}"]["mean"] - level
            for level in levels
        ]
        crps = summary["evaluation"].get(f"uncertainty.{source}.pooled.crps")
        label = source + (f" (CRPS {crps['mean']:.3g})" if _finite(crps) else "")
        axis.plot(levels, gaps, color=color, linestyle=style, marker="o", linewidth=1.4, label=label)
    axis.axhspan(-tolerance, tolerance, color=TOLERANCE, alpha=0.6, linewidth=0, label=f"+- {tolerance:g}")
    axis.axhline(0.0, color=MUTED, linewidth=1.0)
    axis.set_xlabel("probability of the interval", fontsize=8, color=INK)
    axis.set_ylabel("share inside minus probability", fontsize=8, color=INK)
    axis.set_title("calibration of the intervals", fontsize=8, color=INK, loc="left")
    axis.legend(fontsize=7, frameon=False, labelcolor=INK)
    return True


def plot_solver_uncertainty_summary(path: Path, summary: dict, protocol: Protocol, title: str = "") -> bool:
    """The checks of layer 3 and of the intervals which are numbers, in up to three panels.

    The panels are the swap of the solver, the change at stricter tolerances and the calibration of the
    intervals; each is drawn only where the runs hold it, and nothing is written where none does. The
    tables of a report hold the same numbers: this is the figure which says at a glance whether the
    claims are met, with the threshold of each claim as a line.

    Args:
        path: The file.
        summary: The result of `evaluation.summary.summarize`.
        protocol: The protocol, for the thresholds of the claims and the nominal levels.
        title: Title of the figure.

    Returns:
        Whether a figure was written.
    """
    names = list(summary["observables"])
    figure = Figure(figsize=(13.2, 3.8), layout="constrained")
    axes = figure.subplots(1, 3, squeeze=False)[0]
    for axis in axes:
        style_axis(axis)
    drawn = [
        _solver_swap(axes[0], summary, names),
        _numerical_error(axes[1], summary, protocol.claims.solver_difference),
        _calibration_gap(
            axes[2], summary, protocol.uncertainty.nominal_levels, protocol.claims.coverage_tolerance
        ),
    ]
    if not any(drawn):
        return False
    for axis, shown in zip(axes, drawn, strict=True):
        if not shown:
            axis.set_visible(False)
    figure.suptitle(
        title or "solver and intervals against the thresholds of the claims",
        fontsize=10,
        color=INK,
        x=0.01,
        ha="left",
    )
    save_figure(figure, path)
    return True
