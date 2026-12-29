"""Where the files of a run go and how they are read back: folders, loading and the diagnosis."""

import json
import os
import re
import shutil
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from hybridode.data.config import ConfigError, DataConfig, read_data_config
from hybridode.data.io import dataset, dataset_path, runs_dir
from hybridode.evaluation.evaluate import evaluate
from hybridode.reporting.summary_report import write_report
from hybridode.setup.config import LearningConfig
from hybridode.setup.io.load import load, load_model, load_report_models, restore_report
from hybridode.setup.io.runs import commit
from hybridode.tuning.diagnostics import diagnose
from hybridode.tuning.train import train
from tests.conftest import ABSORPTION_SBML


def test_runs_directory(runs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert runs_dir() == runs
    monkeypatch.delenv("HYBRIDODE_RUNS")
    assert runs_dir() == Path.home() / ".cache" / "hybridode" / "runs"


def test_commit() -> None:
    head, dirty = commit()
    assert len(head) == 40 and isinstance(dirty, bool)


@pytest.mark.empty_runs
def test_dataset_is_generated_once(small_config: DataConfig, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO")
    first = dataset(small_config)
    assert dataset_path(small_config).is_file() and "generating" in caplog.text
    caplog.clear()
    second = dataset(small_config)
    assert "generating" not in caplog.text
    np.testing.assert_array_equal(first.y, second.y)


def test_run(run: Path, runs: Path, small_config: DataConfig, small_learning: LearningConfig) -> None:
    """A run holds everything which produced it and what it produced."""
    assert run.parent == runs / small_config.name / small_learning.name / "b_simple_nn"
    assert json.loads((run / "run.json").read_text())["variant"] == "b_simple_nn"
    files = {path.name for path in run.iterdir()}
    assert files == {
        "data.toml",
        "network.toml",
        "run.json",
        "weights.eqx",
        "log.csv",
        "metrics.json",
        "learning.png",
    }
    assert (run / "data.toml").read_text() == small_config.text
    assert (run / "network.toml").read_text() == small_learning.text
    record = json.loads((run / "run.json").read_text())
    assert run.name.endswith(record["commit"][:7]) and record["seed"] == small_config.seed
    assert (record["data"], record["network"]) == (small_config.name, small_learning.name)
    assert (runs / record["dataset"]).is_file()
    assert set(record["packages"]) >= {"hybridode", "sbml2jax", "jax", "equinox", "optax"}
    # what the choice of the checkpoint and the split were
    assert record["subjects"] == {"train": 28, "valid": 10, "test": 10}
    assert record["checkpoint"]["chosen_on"] == "valid"
    log = (run / "log.csv").read_text().splitlines()[1:]
    assert str(record["checkpoint"]["step"]) in {line.split(",")[0] for line in log}


def test_diagnose_from_saved_weights(run: Path) -> None:
    """The weights file is the trained model: the diagnosis of a run can be repeated."""
    first = json.loads((run / "metrics.json").read_text())
    for name in ("metrics.json", "learning.png"):
        (run / name).unlink()
    assert diagnose(run) == first
    assert (run / "learning.png").is_file()


def test_run_of_a_variant_which_no_longer_exists_is_not_loaded(run: Path) -> None:
    """The loader has no way for old run directories: a variant which does not exist is an error."""
    record = json.loads((run / "run.json").read_text())
    record["variant"] = "simple_nn"
    (run / "run.json").write_text(json.dumps(record))
    with pytest.raises(ConfigError, match="variant must be one of"):
        load(run)


def test_a_saved_model_is_loaded_without_its_dataset(run: Path, runs: Path, tmp_path: Path) -> None:
    """A copy of the files of a run is the model: `load_model` needs neither the dataset nor the cache.

    This is what lets a report carry its final models with it: the weights file holds every array, the
    data file and the network file hold the structure.
    """
    data, learning, synthetic, model = load(run)
    times, x = jnp.asarray(synthetic.times), jnp.asarray(synthetic.subset("test").x)
    expected = np.asarray(model.predictor.predict(times, x))
    # the files of the run, somewhere else, without the dataset and the runs directory of the record
    copy = tmp_path / "models" / "run-00"
    copy.mkdir(parents=True)
    for name in ("run.json", "data.toml", "network.toml", "weights.eqx"):
        shutil.copyfile(run / name, copy / name)
    shutil.rmtree(runs / "datasets")
    other_data, other_learning, loaded = load_model(copy)
    assert (other_data.name, other_learning.name) == (data.name, learning.name)
    np.testing.assert_allclose(np.asarray(loaded.predictor.predict(times, x)), expected)


def _report_of(run: Path, tmp_path: Path) -> Path:
    """A report of `run`, which a trained variant needs twice: its seeds are those of an ensemble."""
    second = run.parent / "second"
    if not second.exists():
        shutil.copytree(run, second)
        record = json.loads((second / "run.json").read_text())
        (second / "run.json").write_text(json.dumps(record | {"training_seed": record["training_seed"] + 1}))
    return write_report([run, second], directory=tmp_path / "reports", extrapolation=False).parent


def test_the_models_of_a_report_are_loaded_after_the_cache_is_gone(
    evaluated_run: Path, runs: Path, tmp_path: Path
) -> None:
    """A report carries its final models: deleting the runs and their datasets changes no prediction."""
    data, _, synthetic, model = load(evaluated_run)
    times, x = jnp.asarray(synthetic.times), jnp.asarray(synthetic.subset("test").x)
    expected = np.asarray(model.predictor.predict(times, x))
    # a report of a trained variant holds the seeds of an ensemble: the same model twice is enough here
    second = evaluated_run.parent / "second"
    shutil.copytree(evaluated_run, second)
    record = json.loads((second / "run.json").read_text())
    (second / "run.json").write_text(json.dumps(record | {"training_seed": record["training_seed"] + 1}))
    report = write_report([evaluated_run, second], directory=tmp_path / "reports", extrapolation=False).parent

    document = json.loads((report / "report.json").read_text())
    assert document["models"] == ["models/run-00", "models/run-01"]
    for name in ("weights.eqx", "data.toml", "run.json", "network.toml"):
        assert (report / "models" / "run-00" / name).is_file(), name
    assert not (report / "models" / "run-00" / "dataset.npz").exists()
    # the cache of the runs, with the datasets and the runs themselves, is gone
    shutil.rmtree(runs)
    (other_data, learning, loaded), _ = load_report_models(report)
    assert other_data.name == data.name and learning is not None
    np.testing.assert_allclose(np.asarray(loaded.predictor.predict(times, x)), expected)


def test_the_runs_of_a_report_are_restored_for_another_evaluation(
    evaluated_run: Path, runs: Path, tmp_path: Path
) -> None:
    """A restored run lies in the runs, not in the report, so that an evaluation writes into it."""
    report = _report_of(evaluated_run, tmp_path)
    restored, studies = restore_report(report)

    first, _ = restored
    assert first == runs / "restored" / report.name / "run-00" and (first / "weights.eqx").is_file()
    assert studies == []  # the report of this run names no study
    assert restore_report(report)[0] == restored  # a second call keeps what is there

    # the cache of the datasets is gone as well: the restored run gets its data back and is evaluated
    record = json.loads((first / "run.json").read_text())
    shutil.rmtree(runs / "datasets")
    restore_report(report)
    assert (runs / record["dataset"]).is_file()
    evaluate(first)
    assert (first / "metrics.json").is_file()


def test_a_report_which_carries_no_model_says_so(tmp_path: Path) -> None:
    """An older report names its runs in the cache only: that is an error, not a silent cache lookup."""
    (tmp_path / "report.json").write_text(json.dumps({"runs": ["somewhere/run"]}))
    with pytest.raises(ValueError, match="carries no models"):
        load_report_models(tmp_path)
    (tmp_path / "report.json").write_text(json.dumps({"models": ["models/run-00"]}))
    with pytest.raises(FileNotFoundError, match="which is not in it"):
        load_report_models(tmp_path)


def test_a_restored_run_finds_its_model_file_and_its_data(
    small_data: Path, tiny: LearningConfig, runs: Path, tmp_path: Path
) -> None:
    """The copy of a run holds a relative path to the SBML file which leads nowhere from the copy."""
    directory = tmp_path / "configs" / "data"
    directory.mkdir(parents=True)
    relative = os.path.relpath(ABSORPTION_SBML, directory).replace("\\", "/")
    text = re.sub(r"^path = .*$", f'path = "{relative}"', small_data.read_text(), flags=re.MULTILINE)
    path = directory / "absorption.toml"
    path.write_text(text)
    data = read_data_config(path)
    run = train(data, tiny, variant="b_simple_nn")
    evaluate(run)
    report = _report_of(run, tmp_path)

    shutil.rmtree(runs / "datasets")  # the cache is reset: no dataset, only the report
    (restored, _), _ = restore_report(report)
    record = json.loads((restored / "run.json").read_text())
    # the place of the model does not go into the hash, so the data land in the file the run names
    assert dataset_path(data).relative_to(runs) == Path(record["dataset"])
    assert (runs / record["dataset"]).is_file()
    assert evaluate(restored)["split"] == "test"


def test_diagnosis_and_evaluation_do_not_need_the_model_file(
    small_data: Path, tiny: LearningConfig, tmp_path: Path
) -> None:
    """The copy of the data file in a run has a path to the model relative to another directory."""
    directory = tmp_path / "configs" / "data"
    directory.mkdir(parents=True)
    relative = os.path.relpath(ABSORPTION_SBML, directory).replace("\\", "/")
    text = re.sub(r"^path = .*$", f'path = "{relative}"', small_data.read_text(), flags=re.MULTILINE)
    path = directory / "absorption.toml"
    path.write_text(text)
    run = train(read_data_config(path), tiny, variant="b_simple_nn")
    assert diagnose(run)["valid"]["split"] == "valid"
    assert evaluate(run)["split"] == "test"
    # the scans against the mechanistic model find the file where the run recorded it
    assert (run / "scans.png").is_file()
    # without that record the evaluation goes on and leaves the scans out
    record = json.loads((run / "run.json").read_text())
    del record["model_path"]
    (run / "run.json").write_text(json.dumps(record))
    (run / "scans.png").unlink()
    assert evaluate(run)["split"] == "test" and not (run / "scans.png").exists()
