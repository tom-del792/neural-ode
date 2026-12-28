"""The network file: the architecture, the training and the options of the tuning."""

from pathlib import Path

import pytest

from hybridode.data.config import ConfigError
from hybridode.setup.config import read_learning_config
from tests.conftest import NETWORKS, write_network


def test_the_network_file_of_the_repository() -> None:
    learning = read_learning_config(NETWORKS / "network.toml")
    assert learning.name == "network"
    assert learning.network.width > 0 and learning.training.adam_steps > 0


def test_numerics_are_not_part_of_the_network_file(tmp_path: Path) -> None:
    path = write_network(tmp_path)
    path.write_text(path.read_text().replace("[network]\n", "[network]\nrtol = 1e-3\n"))
    with pytest.raises(ConfigError, match="moved to \\[numerics\\]"):
        read_learning_config(path)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"activation": '"sine"'}, "activation"),
        ({"loss": '"l1"'}, "loss"),
        ({"weight_decay": -0.1}, "weight_decay"),
    ],
)
def test_network_errors(tmp_path: Path, values: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        read_learning_config(write_network(tmp_path, **values))


def test_training_options(tmp_path: Path) -> None:
    """Without the options the training is as before: likelihood, Adam, the seed of the data."""
    path = write_network(tmp_path)
    lines = [line for line in path.read_text().splitlines() if not line.startswith(("loss", "weight_decay"))]
    path.write_text("\n".join(lines))
    training = read_learning_config(path).training
    assert (training.loss, training.weight_decay, training.seed) == ("nll", 0.0, None)
    path.write_text(path.read_text() + '\nloss = "mse"\nweight_decay = 0.01\nseed = 7\n')
    training = read_learning_config(path).training
    assert (training.loss, training.weight_decay, training.seed) == ("mse", 0.01, 7)


def test_missing_key(tmp_path: Path) -> None:
    path = write_network(tmp_path)
    path.write_text(path.read_text().replace("adam_steps", "steps"))
    with pytest.raises(ConfigError, match="adam_steps"):
        read_learning_config(path)


def test_basis_functions(tmp_path: Path) -> None:
    """`basis_functions` of the network is optional, 12 by default, at least 4."""
    default = read_learning_config(NETWORKS / "network.toml")
    assert default.network.basis_functions == 12
    path = tmp_path / "basis.toml"
    path.write_text(default.text.replace("basis_functions = 12", "basis_functions = 3"))
    with pytest.raises(ConfigError, match="basis_functions"):
        read_learning_config(path)


def _without_select(path: Path) -> Path:
    """The network file without its `select` key, so that the default of the key shows."""
    path.write_text(
        "\n".join(line for line in path.read_text().splitlines() if not line.startswith("select"))
    )
    return path


def test_the_network_file_is_a_smooth_network_with_the_mean_squared_error() -> None:
    """The one starting configuration of every network: silu, mse, the checkpoint chosen by mse."""
    training = read_learning_config(NETWORKS / "network.toml").training
    assert read_learning_config(NETWORKS / "network.toml").network.activation == "silu"
    assert (training.loss, training.select) == ("mse", "mse")


def test_tuning_options(tmp_path: Path) -> None:
    """The knobs of the tuning have defaults which leave the training as it was."""
    config = read_learning_config(_without_select(write_network(tmp_path)))
    training = config.training
    assert (training.warmup, training.select, training.noise, training.weights) == (
        0.0,
        "objective",
        "free",
        {},
    )
    assert config.network.output_scale is None
    path = tmp_path / "other.toml"
    path.write_text(
        _without_select(write_network(tmp_path, loss='"mse_log"'))
        .read_text()
        .replace("[network]", "[network]\noutput_scale = 0.01")
        + '\nwarmup = 0.1\nselect = "mse"\nnoise = "fixed"\n[training.weights]\nC = 2.0\n'
    )
    config = read_learning_config(path)
    training = config.training
    assert (training.loss, training.warmup, training.select, training.noise) == (
        "mse_log",
        0.1,
        "mse",
        "fixed",
    )
    assert training.weights == {"C": 2.0} and config.network.output_scale == 0.01


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("warmup = 1.0", "warmup"),
        ('select = "loss"', "select"),
        ('noise = "learned"', "noise"),
        ('noise = "bounded"', "noise"),
        ("[training.weights]\nC = 0.0", "weights"),
    ],
)
def test_tuning_option_errors(tmp_path: Path, text: str, message: str) -> None:
    path = _without_select(write_network(tmp_path))
    path.write_text(path.read_text() + "\n" + text + "\n")
    with pytest.raises(ConfigError, match=message):
        read_learning_config(path)


def test_output_scale_error(tmp_path: Path) -> None:
    path = write_network(tmp_path)
    path.write_text(path.read_text().replace("[network]", "[network]\noutput_scale = 0.0"))
    with pytest.raises(ConfigError, match="output_scale"):
        read_learning_config(path)
