"""Shared fixtures: the configurations of `configs/`, small data and small runs of A and B.

What many tests start from is made once per worker of pytest-xdist and copied into the directory of a test:
the datasets with the spread of their population, the trained and the evaluated run of B, and the fitted
runs of A. A test may change its copy. The tests check the software, not how well a model does, so their
trainings have a few steps (`tiny`, `mini_network`); the run of B is the one which has to learn the data.

A test marked `empty_runs` starts without the datasets, one marked `real_figures` renders its figures.
"""

import base64
import dataclasses
import json
import re
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import jax
import numpy as np
import pytest
from matplotlib.figure import Figure

from hybridode.data.config import DataConfig, read_data_config
from hybridode.data.dataset import REFERENCE_ENV, SyntheticData, generate_data
from hybridode.data.io import RUNS_ENV, dataset, reference_scale
from hybridode.data.studies import STUDIES_ENV, StudiesConfig, read_studies_config
from hybridode.evaluation.evaluate import evaluate
from hybridode.reporting.pdf import NO_PDF_ENV
from hybridode.reporting.summary_report import REPORTS_ENV
from hybridode.setup.blocks.plotting import save_figure
from hybridode.setup.config import LearningConfig, override_learning_config, read_learning_config
from hybridode.tuning.fitting.run import fit_run
from hybridode.tuning.train import train

# the workers compile the same programs: they share what XLA made of them, also with the next run
jax.config.update("jax_compilation_cache_dir", str(Path(__file__).parents[1] / ".pytest_cache" / "jax"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.2)

CONFIGS = Path(__file__).parents[1] / "configs"
#: the six files of `configs/` are flat: the three systems, the network, the tuning and the evaluation
DATA = NETWORKS = CONFIGS
SYSTEMS = ("absorption", "apixaban", "lotka_volterra")
#: sampling times of the small data of the tests
SMALL_TIMES = "[0, 5, 10, 20, 30, 45, 60, 90, 120, 180, 240]"
ABSORPTION_SBML = Path(__file__).parents[2] / "docs" / "content" / "examples" / "absorption.xml"
LOTKA_VOLTERRA_SBML = ABSORPTION_SBML.with_name("lotka_volterra.xml")


#: a valid image of one pixel, which stands for the figures no test looks at
PIXEL = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4//8/AwAI/AL+p5qgoAAAAABJRU5ErkJggg=="
)


def _copy(source: Path, directory: Path, values: dict[str, object], sbml: Path = ABSORPTION_SBML) -> Path:
    """Copies a configuration with other values of keys (every `key = value` line of that key)."""
    text = source.read_text()
    # an absolute path with forward slashes, valid in TOML on every platform
    model = f'path = "{sbml.as_posix()}"'
    text = re.sub(r"^path = .*$", lambda _: model, text, flags=re.MULTILINE)
    for key, value in values.items():
        line = f"{key} = {value} "
        text, count = re.subn(rf"^{key} = [^#\n]*", lambda _, line=line: line, text, flags=re.MULTILINE)
        assert count >= 1, key
    path = directory / source.name
    path.write_text(text)
    return path


def write_data(
    directory: Path, source: str = "absorption.toml", sbml: Path = ABSORPTION_SBML, **values: object
) -> Path:
    """Copies a data file of `configs/` with other values of keys, and the model file `sbml`."""
    return _copy(DATA / source, directory, values, sbml)


def write_network(directory: Path, source: str = "network.toml", **values: object) -> Path:
    """Copies the network file of `configs/` with other values of keys."""
    return _copy(NETWORKS / source, directory, values)


def _environment(patch: pytest.MonkeyPatch, directory: Path, figures: bool = False) -> Path:
    """Sends the generated files below `directory`, with the budget of the tests; returns the runs.

    Variables, not patches, because they also reach the kernel of a notebook, which is another process.
    Without `figures` a figure is drawn but not rendered, which takes most of the time of an evaluation:
    its file is an image of one pixel. No PDF is printed, `test_reporting.py` asks for one.
    """
    runs = directory / "runs"
    patch.setenv(RUNS_ENV, str(runs))
    patch.setenv(REPORTS_ENV, str(directory / "reports"))
    patch.setenv(REFERENCE_ENV, "32")
    patch.setenv(NO_PDF_ENV, "1")
    if not figures:
        patch.setattr(Figure, "savefig", lambda _figure, path, **_options: Path(path).write_bytes(PIXEL))
    return runs


@pytest.fixture(autouse=True)
def runs(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Every test writes its generated files into its own directory, which has the datasets it uses."""
    marked = request.node.get_closest_marker
    figures = marked("real_figures") is not None or "drawn" in request.fixturenames
    directory = _environment(monkeypatch, tmp_path, figures)
    if marked("empty_runs") is None:
        for data, template in (("small_data", "small_datasets"), ("lotka_config", "lotka_datasets")):
            if data in request.fixturenames:
                shutil.copytree(request.getfixturevalue(template), directory, dirs_exist_ok=True)
    return directory


@pytest.fixture(scope="session")
def small_data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The absorption data with few patients."""
    return write_data(tmp_path_factory.mktemp("data"), n_subjects=48, times=SMALL_TIMES)


@pytest.fixture(scope="session")
def small_network(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The small network with few steps."""
    return write_network(
        tmp_path_factory.mktemp("network"), adam_steps=300, lbfgs_steps=20, eval_every=50, batch_size=16
    )


@pytest.fixture(scope="session")
def mini_network(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The network file for the command line: the least training there is."""
    return write_network(
        tmp_path_factory.mktemp("mini"), adam_steps=4, lbfgs_steps=1, eval_every=2, batch_size=16
    )


@pytest.fixture(scope="session")
def small_config(small_data: Path) -> DataConfig:
    return read_data_config(small_data)


@pytest.fixture(scope="session")
def small_learning(small_network: Path) -> LearningConfig:
    return read_learning_config(small_network)


@pytest.fixture(scope="session")
def tiny(small_learning: LearningConfig) -> LearningConfig:
    """A training of a few steps, for tests of what happens before and after it."""
    values = {"training.adam_steps": 8, "training.lbfgs_steps": 1, "training.eval_every": 4}
    return override_learning_config(small_learning, values)


@pytest.fixture(scope="session")
def small_synthetic(small_config: DataConfig) -> SyntheticData:
    return generate_data(small_config)


#: the modules which draw figures and save them with `save_figure`
FIGURE_MODULES = (
    "hybridode.evaluation.figures",
    "hybridode.evaluation.plots",
    "hybridode.evaluation.fit_plots",
    "hybridode.evaluation.uncertainty",
    "hybridode.tuning.fitting.plots",
    "hybridode.tuning.diagnostics",
    "hybridode.tuning.learning_curve",
    "hybridode.tuning.study_plots",
    "hybridode.reporting.summary_plots",
)


@pytest.fixture
def drawn(monkeypatch: pytest.MonkeyPatch) -> dict[str, Figure]:
    """The figures which are saved while the test runs, by file name, so that a test can look into them.

    The figure is still written: the test asserts what is in it (axes, labels, the data of the lines), which
    a file of some size does not say.
    """
    figures: dict[str, Figure] = {}

    def record(figure: Figure, path: Path) -> None:
        figures[Path(path).name] = figure
        save_figure(figure, path)

    for module in FIGURE_MODULES:
        monkeypatch.setattr(f"{module}.save_figure", record)
    return figures


#: the number of observables of apixaban, the largest case: a figure must show all of them
N_MANY = 15
#: the 51 states and 5 primary markers of apixaban
N_FULL = 56


def _with_observables(config: DataConfig, n: int) -> DataConfig:
    """The configuration with `n` observables (the first one repeated)."""
    names = tuple(f"observable_{k:02d}" for k in range(n))
    one = next(iter(config.observables.values()))
    return dataclasses.replace(config, observables=dict.fromkeys(names, one))


def _with_observables_synthetic(synthetic: SyntheticData, config: DataConfig) -> SyntheticData:
    """The synthetic data with the observables of `config` (the measured ones repeated)."""
    n = len(config.observables)
    repeats = -(-n // synthetic.y.shape[-1])

    def tile(array: np.ndarray) -> np.ndarray:
        return np.tile(array, (1, 1, repeats))[..., :n]

    return dataclasses.replace(
        synthetic,
        y=tile(synthetic.y),
        y_clean=tile(synthetic.y_clean),
        mask=tile(synthetic.mask),
        y_names=tuple(config.observables),
        u0=np.zeros((len(synthetic.x), 0)),
        u0_names=(),
    )


@pytest.fixture(scope="session")
def many_config(small_config: DataConfig) -> DataConfig:
    """The configuration of the small case with `N_MANY` observables (the measured ones repeated)."""
    return _with_observables(small_config, N_MANY)


@pytest.fixture(scope="session")
def many_synthetic(small_synthetic: SyntheticData, many_config: DataConfig) -> SyntheticData:
    """The synthetic data of the small case with `N_MANY` observables."""
    return _with_observables_synthetic(small_synthetic, many_config)


@pytest.fixture(scope="session")
def full_config(small_config: DataConfig) -> DataConfig:
    """The configuration of the small case with `N_FULL` observables, the size of the apixaban vector."""
    return _with_observables(small_config, N_FULL)


@pytest.fixture(scope="session")
def full_synthetic(small_synthetic: SyntheticData, full_config: DataConfig) -> SyntheticData:
    """The synthetic data of the small case with `N_FULL` observables."""
    return _with_observables_synthetic(small_synthetic, full_config)


@pytest.fixture(scope="session")
def lotka_config(tmp_path_factory: pytest.TempPathFactory) -> DataConfig:
    """The Lotka-Volterra data with few trajectories: the inputs are the initial values of the observables."""
    return read_data_config(
        write_data(
            tmp_path_factory.mktemp("lotka"),
            "lotka_volterra.toml",
            LOTKA_VOLTERRA_SBML,
            n_subjects=48,
            times="{ start = 0, stop = 5, step = 0.5 }",
        )
    )


@pytest.fixture(scope="session")
def lotka_synthetic(lotka_config: DataConfig) -> SyntheticData:
    return generate_data(lotka_config)


# the made-up study data: two studies' worth of files, read by the tests of the loading, of the
# measures and of the fits in stages

HEADER = [
    *("experiment", "mapping", "x", "DV", "PRED", "DV_SD", "N", "observable", "kind"),
    *("tissue", "route", "application_form", "dosing", "fasting", "health", "coadministration"),
]
CONFIG = """
name = "made-up"
[studies.source]
root = "{root}"
experiments = "simulations"
[studies.source.measurements]
PK = "pk.tsv"
[studies.columns]
study = "experiment"
series = "mapping"
time = "x"
value = "DV"
prediction = "PRED"
sd = "DV_SD"
n = "N"
observable = "observable"
kind = "kind"
metadata = ["dosing", "health"]
[studies.units]
HEIGHT = "centimeter"
[studies.groups.S1]
fm_late = "D10"
"""


def _row(series: str, time: float, value: float, sd: str = "", dosing: str = "SINGLE") -> list[str]:
    fields = {
        "experiment": "S1",
        "mapping": series,
        "x": time,
        "DV": value,
        "PRED": value * 2,
        "DV_SD": sd,
        "N": 6,
    }
    fields |= {"observable": "[Cve]", "kind": "training", "tissue": "PLASMA", "route": "PO"}
    fields |= {"application_form": "TABLET", "dosing": dosing, "fasting": "FASTED", "health": "HEALTHY"}
    fields |= {"coadministration": "NONE"}
    return [str(fields[name]) for name in HEADER]


def _simulation(initial: dict, changes: list | None = None, shift: float = 0.0) -> dict:
    return {
        "type": "Simulation",
        "time_unit": "hr",
        "start": 0.0,
        "end": 48,
        "preinit_changes": {name: {"value": value, "unit": unit} for name, (value, unit) in initial.items()},
        "changes": changes or [],
        "time_shift": shift,
    }


@pytest.fixture
def made_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StudiesConfig:
    """Two studies' worth of files: groups `D1`, `D10` and a repeated `R`, measured in series."""
    monkeypatch.delenv(STUDIES_ENV, raising=False)
    rows = [
        _row("fm_D1", 30, 1.0, sd="0.1"),
        _row("fm_D1", 60, 2.0),
        _row("fm_D10", 30, 3.0),
        _row("fm_R", 60, 4.0, dosing="MULTIPLE"),
        _row("fm_late", 90, 5.0),
    ]
    lines = ["\t".join(HEADER), *("\t".join(row) for row in rows)]
    (tmp_path / "pk.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (tmp_path / "simulations" / "S1").mkdir(parents=True)
    repeated = [{"times": [12, 24], "values": {"DOSE": "DOSE + 5.0"}}]
    simulations = {
        "D1": _simulation({"DOSE": (1, "milligram"), "HEIGHT": (1.8, "meter"), "BW": (70, "kilogram")}),
        "D10": _simulation({"DOSE": (10, "milligram")}),
        "R": _simulation({"DOSE": (5, "milligram")}, repeated, shift=-24),
        "scan": {"type": "Scan"},
    }
    document = {"experiment_id": "S1", "simulations": simulations}
    (tmp_path / "simulations" / "S1" / "S1.json").write_text(json.dumps(document), encoding="utf-8")
    path = tmp_path / "studies.toml"
    path.write_text(CONFIG.format(root=tmp_path.as_posix()), encoding="utf-8")
    return read_studies_config(path)


# the runs which many tests start from, made once per worker and copied


@contextmanager
def _template(tmp_path_factory: pytest.TempPathFactory, *sources: Path) -> Iterator[Path]:
    """A runs directory with a copy of `sources`, into which the block writes with the budget of the tests."""
    with pytest.MonkeyPatch.context() as patch:
        runs = _environment(patch, tmp_path_factory.mktemp("template"))
        for source in sources:
            shutil.copytree(source, runs, dirs_exist_ok=True)
        yield runs


def _only_run(template: Path, runs: Path, variant: str) -> Path:
    """Copies a template into the runs of a test; returns its run of `variant`."""
    shutil.copytree(template, runs, dirs_exist_ok=True)
    (record,) = template.glob(f"**/{variant}/*/run.json")
    return runs / record.parent.relative_to(template)


@pytest.fixture(scope="session")
def small_datasets(tmp_path_factory: pytest.TempPathFactory, small_config: DataConfig) -> Path:
    with _template(tmp_path_factory) as template:
        dataset(small_config)
        reference_scale(small_config)
    return template


@pytest.fixture(scope="session")
def lotka_datasets(tmp_path_factory: pytest.TempPathFactory, lotka_config: DataConfig) -> Path:
    with _template(tmp_path_factory) as template:
        dataset(lotka_config)
        reference_scale(lotka_config)
    return template


@pytest.fixture(scope="session")
def trained_b(
    tmp_path_factory: pytest.TempPathFactory,
    small_datasets: Path,
    small_config: DataConfig,
    small_learning: LearningConfig,
) -> Path:
    with _template(tmp_path_factory, small_datasets) as template:
        train(small_config, small_learning, variant="b_simple_nn")
    return template


@pytest.fixture(scope="session")
def evaluated_b(tmp_path_factory: pytest.TempPathFactory, trained_b: Path) -> Path:
    with _template(tmp_path_factory, trained_b) as template:
        evaluate(_only_run(trained_b, template, "b_simple_nn"))
    return template


@pytest.fixture(scope="session")
def small_a(tmp_path_factory: pytest.TempPathFactory, small_datasets: Path, small_config: DataConfig) -> Path:
    with _template(tmp_path_factory, small_datasets) as template:
        evaluate(fit_run(small_config, n_starts=2, max_iterations=15))
    return template


@pytest.fixture(scope="session")
def lotka_a(tmp_path_factory: pytest.TempPathFactory, lotka_datasets: Path, lotka_config: DataConfig) -> Path:
    with _template(tmp_path_factory, lotka_datasets) as template:
        evaluate(fit_run(lotka_config, n_starts=2, max_iterations=20))
    return template


@pytest.fixture
def run(trained_b: Path, runs: Path) -> Path:
    """A trained and diagnosed run of variant B on the small data, which has learned them."""
    return _only_run(trained_b, runs, "b_simple_nn")


@pytest.fixture
def evaluated_run(evaluated_b: Path, runs: Path) -> Path:
    """The same run after its evaluation on the test patients, without a fit of A to compare with."""
    return _only_run(evaluated_b, runs, "b_simple_nn")


@pytest.fixture
def fitted_a(small_a: Path, runs: Path) -> Path:
    """A fitted and evaluated run of variant A on the small data."""
    return _only_run(small_a, runs, "a_mechanistic")


@pytest.fixture
def fitted_lotka_a(lotka_a: Path, runs: Path) -> Path:
    """A fitted and evaluated run of variant A on Lotka-Volterra."""
    return _only_run(lotka_a, runs, "a_mechanistic")


def falling_loss(run: Path) -> tuple[float, float]:
    """The first and the last training loss of the last stage of a run, in which its times stay the same."""
    rows = [line.split(",") for line in (run / "log.csv").read_text().splitlines()[1:]]
    first = max(i for i, row in enumerate(rows) if i == 0 or row[0] == rows[i - 1][0])
    return float(rows[first][2]), float(rows[-1][2])
