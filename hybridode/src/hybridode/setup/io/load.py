"""The model of a run of any variant, from the files of its directory."""

import json
from pathlib import Path

from hybridode.data.config import DataConfig, read_data_config
from hybridode.data.dataset import SyntheticData, placeholder_data
from hybridode.data.io import load_data, runs_dir
from hybridode.setup.config import LearningConfig, read_learning_config
from hybridode.setup.io.checkpoint import load_weights
from hybridode.setup.variants import TrainedModel, build
from hybridode.setup.variants.a_mechanistic import locate_model


def load(directory: Path) -> tuple[DataConfig, LearningConfig | None, SyntheticData, TrainedModel]:
    """The data and the learning configuration, the synthetic data and the trained model of a run.

    A run of variant A has no network file, so its learning configuration is `None`.
    """
    data, learning, model = load_model(directory)
    record = json.loads((directory / "run.json").read_text())
    synthetic = load_data(runs_dir() / record["dataset"])
    return data, learning, synthetic, model


def load_model(directory: Path) -> tuple[DataConfig, LearningConfig | None, TrainedModel]:
    """The trained model of a run from its own files alone, without its dataset.

    The weights file holds every array of the model: the weights, the constants of the scaling and the
    parameters of the error model. Everything else is the structure, which the data file and the network
    file give (`data.dataset.placeholder_data`), so a saved model is rebuilt wherever its directory is,
    also when the dataset of the run has been deleted or the report folder was archived on its own.

    Args:
        directory: A run, or a copy of its files: `run.json`, `data.toml`, `weights.eqx` and, for a
            trained variant, `network.toml`.

    Returns:
        The data configuration, the learning configuration (`None` for variant A) and the model.
    """
    record = json.loads((directory / "run.json").read_text())
    data = locate_model(read_data_config(directory / "data.toml"), record)
    learning = None if record["network"] is None else read_learning_config(directory / "network.toml")
    model = build(data, learning, placeholder_data(data), record["variant"])
    return data, learning, load_weights(directory / "weights.eqx", model)
