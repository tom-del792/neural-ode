"""The measures of an oscillation: period, lag, missing cycles and the invariant."""

from dataclasses import replace

import numpy as np
import pytest

from hybridode.data.config import DataConfig
from hybridode.data.dataset import SyntheticData
from hybridode.evaluation.oscillation import cycle_metrics, invariant_metrics, lag_error


def test_cycle_errors(lotka_synthetic: SyntheticData, lotka_config: DataConfig) -> None:
    """Compare period, lag, missing cycles and invalid orbits on a common grid."""
    times = np.arange(0, 20.01, 0.125)

    def curves(period: float, delay: float = 0.0) -> np.ndarray:
        return 2 + np.sin(2 * np.pi * (times[None, :, None] - np.array([0, delay])) / period)

    y = curves(4, 0.5)
    data = replace(lotka_synthetic, times=times, y_clean=y, x=lotka_synthetic.x[:1])
    pair = ("y1", "y2")
    assert cycle_metrics(y, data)["y1"]["period_rel_error"] == 0
    assert lag_error(y, data, pair) == 0
    assert cycle_metrics(curves(2), data)["y1"]["period_rel_error"] == pytest.approx(0.5)
    assert lag_error(curves(4, 1), data, pair) == pytest.approx(0.5)
    flat = cycle_metrics(np.ones_like(y), data)["y1"]
    assert flat["missing_peaks"] == 5 and np.isnan(flat["period_rel_error"])
    rates = {"alpha": 1.3, "beta": 0.9, "gamma": 0.8, "delta": 1.8}
    invariant = lotka_config.invariant
    assert invariant is not None and len(invariant.terms) == 4
    assert invariant_metrics(-y, data, invariant, rates)["invalid_orbit"] == 1
    assert invariant_metrics(y, data, invariant, rates)["orbit_median"] >= 0
