"""What the figures of the tuning and the evaluation share: the colors, the style of an axis, saving."""

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

#: a figure with a row or a panel per observable shows at most this many; the others go to further pages,
#: so that a vector of 56 observables is drawn whole and every panel stays readable
PER_PAGE = 20

NETWORK = "#2a78d6"
MECHANISTIC = "#eb6834"
INK = "#3d3d3a"
MUTED = "#8a8980"
GRID = "#e4e3dc"
#: the background of the times beyond the sampling window, where a model extrapolates
BEYOND = "#efeee7"
#: the band a value may stay in (the tolerance of a check) and the line which it must not cross
TOLERANCE = "#cfe6d4"
LIMIT = "#c43d3d"

#: how a model and the truth are drawn where both are in one panel: the model is a wide, half transparent
#: band and the truth a fine dashed line on top of it, so that neither hides the other wherever they agree
MODEL_WIDTH, MODEL_ALPHA = 2.7, 0.48
TRUTH_WIDTH, TRUTH_ALPHA = 1.35, 0.95
TRUTH_DASH = (0, (3.2, 2.4))


def draw_comparison_curves(
    axis: Axes,
    t_truth: np.ndarray | None,
    y_truth: np.ndarray | None,
    t_model: np.ndarray | None,
    y_model: np.ndarray | None,
    alpha: float = 1.0,
    truth_color: str = MECHANISTIC,
    model_color: str = NETWORK,
) -> tuple[object | None, object | None]:
    """Draws the curve of a model and the one it has to reproduce into one panel, both visible.

    The model is a wide, half transparent band and the truth a fine dashed line above it: where the two
    agree the dashed line lies inside the band and both are read, which a thin line over a thin line does
    not allow. Every figure which shows a prediction beside the truth draws them with this.

    Args:
        axis: The panel.
        t_truth: Times of the truth; `None` leaves it out, as does `y_truth`.
        y_truth: The values of the mechanistic model, or of what the model has to meet.
        t_model: Times of the prediction; `None` leaves it out, as does `y_model`.
        y_model: The prediction.
        alpha: Multiplies the transparency of both, for the levels of a scan.
        truth_color: The color of the truth.
        model_color: The color of the prediction.

    Returns:
        The line of the truth and the line of the model, for a legend; `None` for one which is not drawn.
    """
    model = truth = None
    if t_model is not None and y_model is not None:
        (model,) = axis.plot(
            t_model, y_model, color=model_color, linewidth=MODEL_WIDTH, alpha=MODEL_ALPHA * alpha, zorder=3
        )
    if t_truth is not None and y_truth is not None:
        (truth,) = axis.plot(
            t_truth,
            y_truth,
            color=truth_color,
            linewidth=TRUTH_WIDTH,
            linestyle=TRUTH_DASH,
            alpha=TRUTH_ALPHA * alpha,
            zorder=4,
        )
    return truth, model


def shade_beyond(axis: Axes, window_end: float, label: str | None = None) -> None:
    """Marks the times after the sampling window: a grey background and a dotted line at its end."""
    axis.axvspan(window_end, axis.get_xlim()[1], color=BEYOND, zorder=0, linewidth=0, label=label)
    axis.axvline(window_end, color=INK, linestyle=":", linewidth=1.0, zorder=1)


def style_axis(axis) -> None:
    """The look of the axes of all figures."""
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(MUTED)
    axis.tick_params(colors=MUTED, labelsize=7, length=3)
    axis.grid(color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)


def save_figure(figure: Figure, path: Path) -> None:
    """Writes a figure, with the directory if it does not exist."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200, facecolor="white")


def pages(n: int, per_page: int = PER_PAGE) -> list[range]:
    """The indices `0..n-1` in pages of at most `per_page`; one empty page for none."""
    return [range(start, min(start + per_page, n)) for start in range(0, n, per_page)] or [range(0)]


def page_path(path: Path, page: int) -> Path:
    """The file of a page: the first keeps the name, the next ones are `<name>-02.png`, `<name>-03.png`."""
    return path if page == 0 else path.with_name(f"{path.stem}-{page + 1:02d}{path.suffix}")
