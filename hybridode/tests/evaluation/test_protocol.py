"""The evaluation protocol: one file for every variant, its checks and the rows of its measures."""

import shutil
from pathlib import Path

import pytest

from hybridode.data.config import ConfigError, DataConfig
from hybridode.evaluation.evaluate import evaluate
from hybridode.evaluation.protocol import PROTOCOL_PATH, default_protocol, read_protocol
from hybridode.evaluation.report import rows
from hybridode.evaluation.summary import summarize
from hybridode.setup.config import LearningConfig
from hybridode.setup.io.runs import update_record
from hybridode.tuning.train import train


def test_the_protocol_is_one_file_for_every_variant(
    small_config: DataConfig, tiny: LearningConfig, evaluated_run: Path, tmp_path: Path
) -> None:
    """Every variant is reported with the measure list of `configs/evaluation.toml`."""
    layer1 = read_protocol().layer1
    assert [measure.key for measure in layer1.measures][:3] == ["fold.gmfe", "fold.afe", "fold.within_1.25"]
    keys = {}
    neural_ode = train(small_config, tiny, variant="d_neural_ode")
    evaluate(neural_ode)
    for variant, run in (("b_simple_nn", evaluated_run), ("d_neural_ode", neural_ode)):
        # the names of the measures are compared, not their values: the second seed is a copy of the first
        second = tmp_path / variant
        shutil.copytree(run, second)
        update_record(second, training_seed=2)
        summary = summarize([run, second])
        keys[variant] = {name: set(measures) for name, measures in summary["observables"].items()}
        for name, measures in summary["observables"].items():
            for measure in (*layer1.measures, *layer1.checks):
                assert measure.key in measures, (variant, name, measure.key)
    assert keys["b_simple_nn"] == keys["d_neural_ode"]
    # the thresholds of the computation are those of the file: a changed file changes the measures
    other = tmp_path / "evaluation.toml"
    other.write_text(
        read_protocol()
        .text.replace("fold_factors = [1.25, 1.5, 2.0]", "fold_factors = [1.1, 1.5, 3.0]")
        .replace("fold.within_1.25", "fold.within_1.1")
        .replace('fold.within_2"', 'fold.within_3"')
    )
    changed = read_protocol(other)
    assert changed.layer1.fold_factors == (1.1, 1.5, 3.0)
    observables = evaluate(evaluated_run, changed)["observables"]
    assert {"within_1.1", "within_1.5", "within_3"} <= set(observables["C"]["fold"])
    assert "within_2" not in observables["C"]["fold"]
    # the report shows the rows of the changed thresholds, not those of the repository
    report = (evaluated_run / "report.md").read_text()
    assert "share within 1.1-fold" in report and "share within 3-fold" in report
    assert "share within 1.25-fold" not in report


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('key = "fold.within_2"', 'key = "fold.within_7"', "needs its threshold"),
        ('key = "fold.gmfe"', 'key = "fold.afe"', "twice"),
        ("floor_factor = 3.0", "floor_factor = -1.0", "floor"),
        ("count = 5", "count = 4", "count must be"),
        (
            "values = [1001, 1002, 1003, 1004, 1005]",
            "values = [1001, 1001, 1003, 1004, 1005]",
            "count must be",
        ),
        (
            'skill_references = ["oracle", "mechanistic"]',
            'skill_references = ["oracle", "naive"]',
            "skill_references",
        ),
        ("recovery_fold = 1.5", "recovery_fold = 1.0", "recovery_fold"),
        ("nominal_levels = [0.5, 0.8, 0.9, 0.95]", "nominal_levels = [0.5, 1.2]", "nominal levels"),
    ],
)
def test_the_protocol_is_checked(old: str, new: str, message: str, tmp_path: Path) -> None:
    path = tmp_path / "evaluation.toml"
    path.write_text(read_protocol().text.replace(old, new, 1))
    with pytest.raises(ConfigError, match=message):
        read_protocol(path)


def test_the_protocol_names_the_missing_key(tmp_path: Path) -> None:
    path = tmp_path / "evaluation.toml"
    path.write_text(read_protocol().text.replace("swap_solver", "swap_solvers", 1))
    with pytest.raises(ConfigError, match="missing"):
        read_protocol(path)
    with pytest.raises(ConfigError, match="does not exist"):
        read_protocol(tmp_path / "none.toml")


def test_the_protocol_has_fresh_seeds_which_are_no_tuning_seeds() -> None:
    """The seeds of the final evaluation are R different ones, away from the small seeds of the data."""
    protocol = read_protocol()
    assert protocol.seeds.count == len(protocol.seeds.values) == 5
    assert min(protocol.seeds.values) >= 1000


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('section = "layer1"', 'section = "layer4"', "section must be one of"),
        ('label = "bland_altman"', 'label = "goodness_of_fit"', "listed twice"),
    ],
)
def test_a_figure_needs_a_known_section_and_one_entry(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    path = tmp_path / "evaluation.toml"
    path.write_text(PROTOCOL_PATH.read_text().replace(old, new, 1))
    with pytest.raises(ConfigError, match=message):
        read_protocol(path)


def test_the_layers_of_the_rows_without_noise() -> None:
    """Noise-free point errors appear once: against the truth, never against the measurements."""
    protocol = default_protocol()
    keys = {metric.path[0]: metric.layer for metric in rows(protocol, True)}
    assert keys["rmse_truth"] == 2 and "rmse_data" not in keys
    # the fold errors against the measurements and those of the noise floor would repeat the truth
    assert keys["fold_truth"] == 1 and "fold" not in keys and "fold_floor" not in keys
    assert keys["rmse_dense"] == 2
    with_noise = {metric.path[0] for metric in rows(protocol, False)}
    assert {"fold", "fold_truth", "fold_floor"} <= with_noise
    system = {metric.key: metric for metric in rows(protocol, True, scope="system")}
    assert system["drift_p95"].layer == 3 and system["drift_p95"].domain == "G"
    assert "drift_p95" not in keys and "lag_error" in system
