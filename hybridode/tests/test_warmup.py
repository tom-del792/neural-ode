"""The warm-up from the configuration to the evaluated run, and where its files go."""

import json
from pathlib import Path

import numpy as np
import pytest

from hybridode import warmup
from hybridode.cli import main
from hybridode.config import DataConfig, LearningConfig, read_learning_config
from hybridode.runs import commit, dataset_path, runs_dir

from .conftest import write_network


@pytest.fixture
def run(small_config: DataConfig, small_learning: LearningConfig) -> Path:
    return warmup.train(small_config, small_learning)


def test_runs_directory(runs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert runs_dir() == runs
    monkeypatch.delenv("HYBRIDODE_RUNS")
    assert runs_dir() == Path.home() / ".cache" / "hybridode" / "runs"


def test_commit() -> None:
    head, dirty = commit()
    assert len(head) == 40 and isinstance(dirty, bool)


def test_dataset_is_generated_once(small_config: DataConfig, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO")
    first = warmup.dataset(small_config)
    assert dataset_path(small_config).is_file() and "generating" in caplog.text
    caplog.clear()
    second = warmup.dataset(small_config)
    assert "generating" not in caplog.text
    np.testing.assert_array_equal(first.y, second.y)


def test_run(run: Path, runs: Path, small_config: DataConfig, small_learning: LearningConfig) -> None:
    """A run holds everything which produced it and what it produced."""
    assert run.parent == runs / small_config.name / small_learning.name
    files = {path.name for path in run.iterdir()}
    assert files == {
        "data.toml",
        "network.toml",
        "run.json",
        "weights.eqx",
        "log.csv",
        "metrics.json",
        "fits.png",
        "parity.png",
        "learning.png",
    }
    assert (run / "data.toml").read_text() == small_config.text
    assert (run / "network.toml").read_text() == small_learning.text
    record = json.loads((run / "run.json").read_text())
    assert run.name.endswith(record["commit"][:7]) and record["seed"] == small_config.seed
    assert (record["data"], record["network"]) == (small_config.name, small_learning.name)
    assert (runs / record["dataset"]).is_file()
    assert set(record["packages"]) >= {"hybridode", "sbml2jax", "jax", "equinox", "optax"}


def test_network_learns_the_panel(run: Path) -> None:
    """Validation patients, which the training has not seen, are predicted."""
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["n_train"] == 36 and metrics["n_valid"] == 12
    for part in ("train", "valid"):
        for name in ("C", "E"):
            assert metrics["observables"][part][name]["r2_truth"] > 0.9, (part, name)
    assert set(metrics["error_model"]["C"]) == {
        "proportional",
        "proportional_data",
        "additive",
        "additive_data",
    }


def test_evaluate_from_saved_weights(run: Path) -> None:
    """The weights file is the trained model: the evaluation of a run can be repeated."""
    first = json.loads((run / "metrics.json").read_text())
    for name in ("metrics.json", "fits.png"):
        (run / name).unlink()
    assert warmup.evaluate(run) == first
    assert (run / "fits.png").is_file()


def test_command_line(
    small_data: Path, small_network: Path, runs: Path, capsys: pytest.CaptureFixture
) -> None:
    main(["generate", str(small_data)])
    assert len(list((runs / "datasets").glob("*/dataset.npz"))) == 1
    main(["train", str(small_data), str(small_network)])
    assert "r2_truth" in capsys.readouterr().out
    (run,) = (runs / "warmup_absorption" / "mlp_small").iterdir()
    main(["evaluate", str(run)])
    assert "r2_truth" in capsys.readouterr().out


def test_training_seed(small_config: DataConfig, small_learning: LearningConfig, tmp_path: Path) -> None:
    """A seed of the network file changes the initial weights, not the data."""
    path = Path(tmp_path) / "seeded.toml"
    path.write_text(small_learning.text + "\nseed = 7\n")
    seeded = read_learning_config(path)
    panel = warmup.dataset(small_config)
    first = warmup.build(small_config, small_learning, panel).network.network.layers[0].weight
    second = warmup.build(small_config, seeded, panel).network.network.layers[0].weight
    assert not np.allclose(first, second)
    assert warmup.training_seed(small_config, small_learning) == small_config.seed
    assert warmup.training_seed(small_config, seeded) == 7


def test_mean_squared_error_loss(small_config: DataConfig, tmp_path: Path) -> None:
    """With the mean squared error the network learns the panel, the error model is not trained."""
    path = write_network(tmp_path, loss='"mse"', adam_steps=300, lbfgs_steps=20, eval_every=50, batch_size=16)
    run = warmup.train(small_config, read_learning_config(path))
    metrics = json.loads((run / "metrics.json").read_text())
    for name in ("C", "E"):
        assert metrics["observables"]["valid"][name]["r2_truth"] > 0.9, name
        assert metrics["error_model"][name]["proportional"] == pytest.approx(0.05)
