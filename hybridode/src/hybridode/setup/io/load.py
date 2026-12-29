"""The model of a run of any variant, from the files of its directory."""

import json
import shutil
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


def load_report_models(report_dir: Path) -> list[tuple[DataConfig, LearningConfig | None, TrainedModel]]:
    """The models of the final runs of a report, from the copies which the report itself carries.

    `reporting.summary_report.write_report` puts every final model into `models/run-00`, `models/run-01`
    and so on and names them in `report.json`, so a report is read again without the cache of the runs.

    Args:
        report_dir: The folder of a report, which holds its `report.json`.

    Returns:
        One `(data, learning, model)` for every final run, in the order of the report.

    Raises:
        FileNotFoundError: The folder holds no `report.json`, or a model it names is not there.
        ValueError: The report was written before the models were kept, so it names none.
    """
    folders, _ = _carried_models(report_dir)
    return [load_model(directory) for directory in folders]


def restore_report(report_dir: Path) -> tuple[list[Path], list[Path]]:
    """The runs and the studies of a report, ready to be evaluated and reported again without training.

    The models the report carries are copied into `restored/<report>/run-00`, `run-01` and so on of the
    runs, because `evaluation.evaluate` writes its numbers next to the weights and a report is never
    written into. The studies stay where they are: a report names them in the cache, which it does not
    copy, so they are only there as long as the cache is.

    Args:
        report_dir: The folder of a report, which holds its `report.json`.

    Returns:
        The runs of the final models, in the order of the report, and the studies of its tuning, those
        of them which are still in the cache.

    Raises:
        FileNotFoundError: The folder holds no `report.json`, or a model it names is not there.
        ValueError: The report was written before the models were kept, so it names none.
    """
    folders, document = _carried_models(report_dir)
    runs = []
    for source in folders:
        target = runs_dir() / "restored" / report_dir.name / source.name
        if not target.exists():
            shutil.copytree(source, target)
        runs.append(target)
    studies = [runs_dir() / name for name in document.get("studies", [])]
    return runs, [study for study in studies if (study / "study.json").is_file()]


def _carried_models(report_dir: Path) -> tuple[list[Path], dict]:
    """The model folders a report carries, and its `report.json`."""
    document = json.loads((report_dir / "report.json").read_text(encoding="utf-8"))
    relative = document.get("models")
    if not relative:
        raise ValueError(
            f"{report_dir.name} carries no models: it was written before a report kept them, and the "
            "runs of its field `runs` are the only copy"
        )
    folders = []
    for name in relative:
        directory = report_dir / name
        if not (directory / "weights.eqx").is_file():
            raise FileNotFoundError(f"{report_dir.name} names the model {name}, which is not in it")
        folders.append(directory)
    return folders, document
