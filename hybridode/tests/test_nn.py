"""The network of the warm-up."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from mlcore.fit import is_trainable

from hybridode.config import NetworkConfig
from hybridode.data.dataset import Panel
from hybridode.nn.panel import PanelNetwork


def test_panel_network(small_panel: Panel) -> None:
    network = PanelNetwork.create(
        small_panel, NetworkConfig(width=8, depth=2, activation="tanh"), jax.random.PRNGKey(0)
    )
    times, x = jnp.asarray(small_panel.times), jnp.asarray(small_panel.x[:5])
    prediction = network.predict(times, x)
    assert prediction.shape == (5, len(times), 2)
    np.testing.assert_allclose(prediction[3, 4], network(times[4], x[3]), rtol=1e-12)
    # scaled to the training patients: the scaled inputs are standardized
    train = small_panel.subset(train=True)
    assert network.time_step == 5.0
    np.testing.assert_allclose(network.scale_in.shift[2:], np.log(train.x).mean(axis=0), rtol=1e-12)
    measured = np.where(train.mask, train.y, np.nan)
    np.testing.assert_allclose(network.scale_out.shift, np.nanmean(measured, axis=(0, 1)), rtol=1e-12)
    np.testing.assert_allclose(network.scale_out.scale, np.nanstd(measured, axis=(0, 1)), rtol=1e-12)


def test_scaling_is_not_trained(small_panel: Panel) -> None:
    network = PanelNetwork.create(
        small_panel, NetworkConfig(width=8, depth=2, activation="tanh"), jax.random.PRNGKey(0)
    )
    params, static = eqx.partition(network, is_trainable)
    assert params.scale_in.shift is None and params.scale_out.scale is None and params.time_step is None
    assert static.network.layers[0].weight is None
    assert params.network.layers[0].weight is not None
