"""The warm-up: a plain network learns the panel which the mechanistic model simulates.

No hybrid model yet. The steps are the ones of every later variant: generate
the data, train, evaluate; each writes its files below `hybrid.runs.runs_dir`.
"""

import csv
import json
import logging
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from hybrid.config import DataConfig, LearningConfig, read_data_config, read_learning_config
from hybrid.data.dataset import STREAM_TRAINING, Panel, generate_panel, rng
from hybrid.data.io import load_panel, save_panel
from hybrid.evaluation.metrics import panel_metrics
from hybrid.evaluation.plots import plot_fits, plot_learning, plot_parity, spread_subjects
from hybrid.nn.panel import PanelNetwork
from hybrid.runs import dataset_path, new_run, runs_dir
from hybrid.training.checkpoint import load_weights, save_weights
from hybrid.training.fit import FitSettings, fit
from hybrid.training.loss import ErrorModel, gaussian_nll, mean_squared_error

logger = logging.getLogger(__name__)


class WarmupModel(eqx.Module):
    """What is trained in the warm-up: the network and the error model of the measurements."""

    network: PanelNetwork
    error: ErrorModel


def dataset(config: DataConfig, regenerate: bool = False) -> Panel:
    """The panel of the data: loaded from its file, or generated and saved if it does not exist."""
    path = dataset_path(config)
    if path.is_file() and not regenerate:
        logger.info("dataset %s", path)
        return load_panel(path)
    logger.info("generating %d patients", config.n_subjects)
    panel = generate_panel(config)
    save_panel(path, panel)
    logger.info("dataset written to %s", path)
    return panel


def training_seed(data: DataConfig, learning: LearningConfig) -> int:
    """The seed of the initial weights and the batches: of the network file, else of the data."""
    return data.seed if learning.training.seed is None else learning.training.seed


def training_rng(data: DataConfig, learning: LearningConfig) -> np.random.Generator:
    """The random numbers of the batches of the training."""
    if learning.training.seed is None:
        return rng(data, STREAM_TRAINING)
    return np.random.default_rng([learning.training.seed, STREAM_TRAINING])


def build(data: DataConfig, learning: LearningConfig, panel: Panel) -> WarmupModel:
    """The untrained model of a run, with the initial weights of the training seed."""
    key = jax.random.PRNGKey(training_seed(data, learning))
    network = PanelNetwork.create(panel, learning.network, key)
    return WarmupModel(network=network, error=ErrorModel.create(network.scale_out.scale))


def loss(
    model: WarmupModel,
    times: jax.Array,
    x: jax.Array,
    y: jax.Array,
    mask: jax.Array,
    kind: str = "nll",
) -> jax.Array:
    """The loss of the measurements `y` of the patients `x`.

    `nll` is the negative log-likelihood under the error model, which is
    trained with the network; `mse` the mean squared error in units of the
    scale of each observable, which leaves the error model as it is.
    """
    prediction = model.network.predict(times, x)
    if kind == "mse":
        return mean_squared_error(prediction, y, model.network.scale_out.scale, mask)
    return gaussian_nll(prediction, y, model.error.sigma(prediction), mask)


def train(data: DataConfig, learning: LearningConfig, regenerate: bool = False) -> Path:
    """Trains a network on the data and evaluates it.

    Returns:
        The directory of the run with `data.toml`, `network.toml`, `run.json`,
        `weights.eqx`, `log.csv`, `metrics.json` and the figures.
    """
    panel = dataset(data, regenerate)
    directory = new_run(data, learning)
    logger.info("run %s", directory)
    times = jnp.asarray(panel.times)
    parts = [panel.subset(train=True), panel.subset(train=False)]
    settings = FitSettings(
        batch_size=learning.training.batch_size,
        adam_steps=learning.training.adam_steps,
        learning_rate=learning.training.learning_rate,
        lbfgs_steps=learning.training.lbfgs_steps,
        eval_every=learning.training.eval_every,
        weight_decay=learning.training.weight_decay,
    )
    model, log = fit(
        build(data, learning, panel),
        lambda m, x, y, mask: loss(m, times, x, y, mask, learning.training.loss),
        *((part.x, part.y, part.mask) for part in parts),
        settings,
        training_rng(data, learning),
    )
    save_weights(directory / "weights.eqx", model)
    with (directory / "log.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["step", "phase", "train", "valid"])
        writer.writeheader()
        writer.writerows(log)
    evaluate(directory)
    return directory


def load(directory: Path) -> tuple[DataConfig, LearningConfig, Panel, WarmupModel]:
    """The data and the learning configuration, the panel and the trained model of a run."""
    data = read_data_config(directory / "data.toml")
    learning = read_learning_config(directory / "network.toml")
    record = json.loads((directory / "run.json").read_text())
    panel = load_panel(runs_dir() / record["dataset"])
    return data, learning, panel, load_weights(directory / "weights.eqx", build(data, learning, panel))


def evaluate(directory: Path) -> dict:
    """Writes `metrics.json` and the figures of a run from its saved weights.

    Returns:
        The metrics: errors per observable on the training and the validation
        patients, and the trained error model next to the one of the data.
    """
    data, learning, panel, model = load(directory)
    predict = jax.jit(lambda times, x: model.network.predict(times, x))
    times = jnp.asarray(panel.times)
    metrics: dict = {"observables": {}, "error_model": {}}
    for name, part in (("train", panel.subset(train=True)), ("valid", panel.subset(train=False))):
        prediction = np.asarray(predict(times, jnp.asarray(part.x)))
        metrics["observables"][name] = panel_metrics(prediction, part)
        metrics[f"n_{name}"] = len(part.x)
    for k, (name, observable) in enumerate(data.observables.items()):
        metrics["error_model"][name] = {
            "proportional": float(model.error.proportional[k]),
            "proportional_data": observable.proportional,
            "additive": float(model.error.additive[k]),
            "additive_data": observable.additive,
        }
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    valid = panel.subset(train=False)
    rows = spread_subjects(valid, 4)
    dense = np.linspace(panel.times[0], panel.times[-1], 201)
    plot_fits(
        directory / "fits.png",
        valid,
        rows,
        dense,
        np.asarray(predict(jnp.asarray(dense), jnp.asarray(valid.x[rows]))),
        f"{data.name}, {learning.name}: validation patients",
    )
    plot_parity(
        directory / "parity.png",
        valid,
        np.asarray(predict(times, jnp.asarray(valid.x))),
        f"{data.name}, {learning.name}: validation patients, all sampling times",
    )
    log_path = directory / "log.csv"
    if log_path.is_file():
        with log_path.open(newline="") as file:
            log = [
                {
                    "step": int(row["step"]),
                    "phase": row["phase"],
                    "train": float(row["train"]),
                    "valid": float(row["valid"]),
                }
                for row in csv.DictReader(file)
            ]
        plot_learning(directory / "learning.png", log, f"{data.name}, {learning.name}: training")
    return metrics
