"""The figures over the final runs together, drawn from their metrics alone."""

import json
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

from hybridode.data.dataset import SyntheticData
from hybridode.evaluation.summary_plots import plot_seed_spread


@pytest.fixture
def synthetic(small_synthetic: SyntheticData) -> SyntheticData:
    return small_synthetic.subset("test")


def test_the_seed_spread_leaves_out_a_measure_which_no_run_holds(
    synthetic: SyntheticData, tmp_path: Path, drawn: dict[str, Figure]
) -> None:
    """Without noise there is no floor to beat: the skill against it is `nan` and is no panel."""
    runs = []
    for k in range(2):
        run = tmp_path / f"clean{k}"
        run.mkdir()
        observables = {
            name: {"nrmse_truth": 0.1 * (k + 1), "nrmse_curve": 0.2, "skill_data": float("nan")}
            for name in synthetic.y_names
        }
        (run / "metrics.json").write_text(json.dumps({"test": {"observables": observables}}))
        runs.append(run)
    plot_seed_spread(tmp_path / "seeds.png", runs, "t")
    axes = drawn["seeds.png"].axes
    assert [axis.get_title(loc="left") for axis in axes] == [
        "RMSE / spread, measured points",
        "RMSE / spread, curve",
    ]


def test_the_seed_spread_has_a_point_per_run_and_observable(
    synthetic: SyntheticData, tmp_path: Path, drawn: dict[str, Figure]
) -> None:
    runs = []
    for k in range(3):
        run = tmp_path / f"run{k}"
        run.mkdir()
        observables = {
            name: {"nrmse_truth": 0.1 * (k + 1), "nrmse_curve": 0.2, "skill_data": 0.9}
            for name in synthetic.y_names
        }
        (run / "metrics.json").write_text(json.dumps({"test": {"observables": observables}}))
        runs.append(run)
    plot_seed_spread(tmp_path / "seeds.png", runs, "t")
    axes = drawn["seeds.png"].axes
    assert len(axes) == 3  # the three measures
    for axis in axes:
        assert [label.get_text() for label in axis.get_xticklabels()] == list(synthetic.y_names)
        assert all(len(points.get_offsets()) == 3 for points in axis.collections)
        assert len(axis.collections) == len(synthetic.y_names)
    # the mean line of the first measure lies at the mean of the three runs
    assert np.allclose(sorted({line.get_ydata()[0] for line in axes[0].lines}), 0.2)
