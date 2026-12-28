"""The Spline-Proxy (variant C): the basis functions, the range of the times and a run."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hybridode.data.config import DataConfig
from hybridode.data.dataset import SyntheticData
from hybridode.evaluation.evaluate import evaluate
from hybridode.setup.config import LearningConfig, NetworkConfig
from hybridode.setup.io.load import load
from hybridode.setup.variants.c_spline import Spline
from hybridode.tuning.diagnostics import diagnose
from hybridode.tuning.train import train


def test_spline_network(small_synthetic: SyntheticData) -> None:
    """Variant C: coefficients of cubic B-splines, any time within the data."""
    config = NetworkConfig(width=8, depth=2, activation="tanh", basis_functions=6)
    network = Spline.create(small_synthetic, config, jax.random.PRNGKey(0))
    assert network.output == "c_spline"
    assert network.network.layers[-1].weight.shape == (6 * len(small_synthetic.y_names), 8)
    times, x = jnp.linspace(0.0, 240.0, 977), jnp.asarray(small_synthetic.x[:3])
    basis = network.basis_values(times)
    assert basis.shape == (977, 6) and np.all(basis >= 0)
    np.testing.assert_allclose(basis.sum(axis=1), 1.0, rtol=1e-12)
    prediction = jax.jit(lambda t, x: network.predict(t, x))(times, x)
    assert prediction.shape == (3, 977, len(small_synthetic.y_names))
    # smooth: the curve is the same at a time, whatever the other times are
    np.testing.assert_allclose(network.predict(times[100:103], x), prediction[:, 100:103], rtol=1e-12)
    # a single coefficient vector per patient and observable gives the whole curve
    coefficients = network.network(network.scale_in(x[1])).reshape(6, len(small_synthetic.y_names))
    np.testing.assert_allclose(prediction[1], network.scale_out.inverse(basis @ coefficients), rtol=1e-12)


@pytest.mark.parametrize("jit", [False, True])
def test_spline_network_rejects_times_outside(small_synthetic: SyntheticData, jit: bool) -> None:
    network = Spline.create(
        small_synthetic, NetworkConfig(width=8, depth=2, activation="tanh"), jax.random.PRNGKey(0)
    )
    predict = jax.jit(lambda t, x: network.predict(t, x)) if jit else network.predict
    with pytest.raises(Exception, match="only times from 0 to 240"):
        jax.block_until_ready(predict(jnp.asarray([0.0, 241.0]), jnp.asarray(small_synthetic.x[:2])))


def test_curve_run(small_config: DataConfig, small_learning: LearningConfig, runs: Path) -> None:
    """Training, saving, loading and evaluating a run of variant C, which gives a whole curve."""
    output = "c_spline"
    run = train(small_config, small_learning, variant=output)
    assert run.parent == runs / small_config.name / small_learning.name / output
    assert json.loads((run / "run.json").read_text())["variant"] == output
    metrics = json.loads((run / "metrics.json").read_text())
    for name in ("C", "E"):
        assert metrics["valid"]["observables"][name]["r2_truth"] > 0.6, name
    assert load(run)[3].predictor.output == output
    (run / "metrics.json").unlink()
    assert diagnose(run) == metrics
    assert evaluate(run)["n_subjects"] == 10
