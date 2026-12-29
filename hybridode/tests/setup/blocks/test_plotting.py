"""What every figure shares: the pages of many observables and the overlay of a model and the truth."""

from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure

from hybridode.setup.blocks.plotting import (
    BEYOND,
    MECHANISTIC,
    MODEL_ALPHA,
    MODEL_WIDTH,
    NETWORK,
    TRUTH_ALPHA,
    TRUTH_WIDTH,
    draw_comparison_curves,
    page_path,
    pages,
    shade_beyond,
)

TIMES = np.linspace(0.0, 10.0, 11)


def _axis():
    return Figure().subplots()


def test_pages_of_many_observables() -> None:
    assert pages(3, 20) == [range(0, 3)]
    assert pages(45, 20) == [range(0, 20), range(20, 40), range(40, 45)]
    # a case without observables still has one page, which stays empty
    assert pages(0) == [range(0)]


def test_page_path() -> None:
    first = page_path(Path("report/curves.png"), 0)
    assert first.name == "curves.png"
    assert page_path(first, 1).name == "curves-02.png"
    assert page_path(first, 9).name == "curves-10.png"


def test_the_truth_lies_above_the_model_and_both_stay_visible() -> None:
    """The model is a wide transparent band, the truth a fine dashed line on top of it."""
    axis = _axis()
    truth, model = draw_comparison_curves(axis, TIMES, TIMES, TIMES, TIMES + 1)
    assert model.get_color() == NETWORK and truth.get_color() == MECHANISTIC
    assert model.get_linewidth() > truth.get_linewidth()
    assert model.get_alpha() < truth.get_alpha()
    assert truth.get_zorder() > model.get_zorder()
    assert truth.get_linestyle() != "-"
    np.testing.assert_array_equal(model.get_ydata(), TIMES + 1)


def test_a_level_of_a_scan_fades_both_curves() -> None:
    axis = _axis()
    truth, model = draw_comparison_curves(axis, TIMES, TIMES, TIMES, TIMES, alpha=0.5)
    assert model.get_alpha() == MODEL_ALPHA * 0.5
    assert truth.get_alpha() == TRUTH_ALPHA * 0.5
    assert (model.get_linewidth(), truth.get_linewidth()) == (MODEL_WIDTH, TRUTH_WIDTH)


def test_a_curve_which_is_not_there_is_not_drawn() -> None:
    """Where no truth is known (study data) only the prediction is drawn, and nothing fails."""
    axis = _axis()
    truth, model = draw_comparison_curves(axis, None, None, TIMES, TIMES)
    assert truth is None and model is not None
    assert len(axis.lines) == 1
    assert draw_comparison_curves(axis, TIMES, TIMES, None, None)[1] is None


def test_the_times_beyond_the_window_are_marked() -> None:
    axis = _axis()
    axis.plot(TIMES, TIMES)
    shade_beyond(axis, 6.0, label="extrapolation")
    (line,) = [line for line in axis.lines if line.get_linestyle() == ":"]
    assert line.get_xdata()[0] == 6.0
    assert any(patch.get_facecolor() == to_rgba(BEYOND) for patch in axis.patches)
