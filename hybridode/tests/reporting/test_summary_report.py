"""The Single-Variant Report: its sections, its figures and the verdicts on the claims."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from hybridode.data.config import DataConfig, with_regime
from hybridode.data.io import runs_dir
from hybridode.evaluation.evaluate import evaluate
from hybridode.evaluation.protocol import FIGURE_SECTIONS, default_protocol
from hybridode.reporting import summary_report
from hybridode.reporting.claims import NOT_ASSESSABLE, NOT_SUPPORTED, SUPPORTED, assess
from hybridode.reporting.summary_report import REPORTS_ENV, reports_dir, write_report
from hybridode.setup.config import LearningConfig
from hybridode.tuning.fitting.run import reference_run
from hybridode.tuning.learning_curve import learning_curve
from hybridode.tuning.record import write_record
from hybridode.tuning.repeat import repeat
from hybridode.tuning.space import read_tuning_config, read_tuning_figures
from hybridode.tuning.study import run_study
from hybridode.tuning.study_plots import plot_study
from tests.reporting.conftest import SEEDS, clock, final_runs

TUNING = (
    'name = "tiny"\ngoal = "a test"\n[budget]\ntrials = 2\ntime_limit = 600\n'
    '[space."training.learning_rate"]\nrole = "nuisance"\nkind = "log"\nlow = 1e-3\nhigh = 3e-2\n'
    '[fixed]\n"training.select" = "mse"\n'
)


SECTIONS = (
    "## 1. Model specification and delta to variant A",
    "## 2. Data regime and provenance",
    "## 3. Tuning summary and diagnostics",
    "## 4. Test-set evaluation and diagnostics",
    "## 5. Synthesis and interpretation",
)


def test_reports_folder_is_ignored_by_git(monkeypatch: pytest.MonkeyPatch) -> None:
    """The reports are generated files: the folder of the module is in the `.gitignore`."""
    monkeypatch.delenv(REPORTS_ENV)
    folder = reports_dir()
    if shutil.which("git") is None or folder.name != ".reports":
        pytest.skip("needs git and the source tree of the module")
    probe = folder / "20260101-000000--b_simple_nn--absorption" / "report.md"
    status = subprocess.run(
        ["git", "-C", str(folder.parent), "check-ignore", "-q", str(probe)],
        capture_output=True,
        check=False,
    ).returncode
    if status == 128:
        pytest.skip("not a git repository")
    assert status == 0, "hybridode/.reports/ is not ignored by git"


def document_models(folder: Path) -> list:
    return json.loads((folder / "report.json").read_text())["models"]


def test_report_without_a_study(
    small_config: DataConfig, tiny: LearningConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Five sections, the values of every seed, the verdicts and the marks of a demonstration."""
    monkeypatch.setattr(summary_report, "reports_dir", lambda: tmp_path / "reports")
    monkeypatch.setattr(summary_report, "datetime", clock())
    runs = final_runs(small_config, tiny)
    # a figure of many observables has further pages, `<name>-02.png` (`page_path`): all are in the report
    shutil.copyfile(runs[0] / "goodness_of_fit.png", runs[0] / "goodness_of_fit-02.png")
    report = write_report(runs)
    name = f"20260101-120000--b_simple_nn--{small_config.name}"
    assert report == tmp_path / "reports" / name / "report.md"
    files = {path.name for path in report.parent.iterdir()}
    assert {"report.json", "report.md"} <= files and "report.pdf" not in files  # NO_PDF_ENV
    for label in ("splits", "goodness-of-fit", "bland-altman", "curve-parity", "seed-spread", "scans"):
        assert f"{label}.png" in files, label
    text = report.read_text()
    # the final runs are the members of the deep ensemble: its intervals and its figure are in section 4
    assert "interval-calibration-ensemble.png" in files
    assert "goodness-of-fit-02.png" in files and "](goodness-of-fit-02.png)" in text
    # the figures stand below the heading of their family, each with its title and once how to read it
    shown = text.split("### Figures\n")[1].split("### Per-seed values")[0]
    parts = [shown.index(f"#### {heading}\n") for heading in FIGURE_SECTIONS.values()]
    assert parts == sorted(parts)
    layer1, layer2, extrapolation, uncertainty, layer3 = (
        shown[start:end] for start, end in zip(parts, [*parts[1:], None], strict=True)
    )
    # B predicts at any time and for any input: both extrapolation figures are drawn
    assert "](extrapolation-time.png)" in extrapolation
    assert "](extrapolation-state-dose.png)" in extrapolation
    assert "](goodness-of-fit.png)" in layer1 and "](pkpd-parity.png)" in layer1
    assert "](splits.png)" in layer2 and "](seed-spread.png)" in layer2 and "](scans.png)" in layer2
    assert "](interval-calibration-ensemble.png)" in uncertainty and "2 final runs" in uncertainty
    assert "](speed-accuracy.png)" in layer3 and "solver-steps.png" not in shown  # B has no solver
    for figure in default_protocol().figures:
        exists = f"{figure.label.replace('_', '-')}.png" in files
        assert shown.count(figure.description) == exists, figure.label
    # the report carries the model of every final run, so that it is read again without the cache
    assert document_models(report.parent) == ["models/run-00", "models/run-01"]
    for name in ("weights.eqx", "data.toml", "run.json", "network.toml"):
        assert (report.parent / "models" / "run-00" / name).is_file(), name
    assert "Source of the uncertainty: **measurement + parameter**" in text
    assert "uncertainty.measurement + parameter.pooled.nll" not in text.split("### Per-seed values")[1]
    positions = [text.index(heading) for heading in SECTIONS]
    assert positions == sorted(positions)
    for part in ("train (optimistic)", "valid (optimistic)", "| test |", "### Cost, on the test patients"):
        assert part in text
    assert "### Layer 3: surrogate checks" in text and "### Uncertainty: NLL, CRPS" in text
    # section 1: the delta to A, the parameters, the frozen numerics
    assert "structural change against A" in text and "frozen numerics" in text
    # section 2: provenance
    assert "dataset hash" in text and f"split seed {small_config.split_seed}" in text
    # section 3: no study
    assert "*less tuned*" in text and "**less tuned**" in text.split("## 1.")[0]
    # section 4: the value of every seed, for every observable and for the scalar quantities
    seeds = text[text.index("### Per-seed values") :]
    assert "| layer | measure | 1000 | 1001 |" in seeds and "| quantity | 1000 | 1001 |" in seeds
    assert seeds.count("| 2 | RMSE against the truth, measured points |") == len(small_config.measured_names)
    # section 5: a verdict on every claim which applies to B
    for claim in (
        "Reproduces the mechanistic system",
        "Accelerates the simulation",
        "Calibrated uncertainty",
    ):
        assert claim in text.split("## 5.")[1]
    document = json.loads(report.with_suffix(".json").read_text())
    assert document["tuning"] == [] and document["summary"]["seeds"] == [1000, 1001]
    assert document["status"]["demonstration"] is True  # two runs, the protocol has five
    assert "**DEMONSTRATION" in text
    assert all(not Path(run).is_absolute() for run in document["runs"])
    assert document["summary"]["observables"]["C"]["nrmse_truth"]["values"]
    with pytest.raises(FileExistsError):
        write_report(runs)


@pytest.mark.usefixtures("two_seeds")
def test_report_with_two_studies(small_config: DataConfig, tiny: LearningConfig, tmp_path: Path) -> None:
    """The launch records of every study in order with their verdicts, the best study in full."""
    path = tmp_path / "study.toml"
    path.write_text(TUNING)
    rejected = run_study(small_config, tiny, read_tuning_config(path), "b_simple_nn")
    write_record(rejected, "reject")
    plot_study(rejected)
    adopted = run_study(small_config, tiny, read_tuning_config(path), "b_simple_nn")
    repeat(adopted, n_seeds=2)
    learning_curve(adopted, shares=(0.5, 1.0), n_seeds=1)
    write_record(adopted, "adopt")
    plot_study(adopted)
    runs = final_runs(small_config, tiny)

    report = write_report(runs, [rejected, adopted], tmp_path / "out", demonstration="reduced budget")
    text = report.read_text()
    for part in (
        "### Launch record 1:",
        "### Launch record 2:",
        "(reject)",
        "(adopt)",
        "Frozen winning configuration",
        "### The best trial over seeds (the equivalence band)",
        "### Learning curve over the amount of data",
        "### Trials of `tiny`",
        "(best)",
        "### Information criteria, training patients",
    ):
        assert part in text, part
    assert text.index("### Launch record 1:") < text.index("### Launch record 2:")
    assert "**DEMONSTRATION" in text and "reduced budget" in text and "**less tuned**" not in text
    document = json.loads(report.with_suffix(".json").read_text())
    assert [study["verdict"] for study in document["tuning"]] == ["reject", "adopt"]
    assert document["tuning"][1]["best_trial"] in (0, 1) and len(document["tuning"][1]["trials"]) == 2
    assert document["tuning"][1]["repeat"]["select_loss"]["n"] == 2
    assert document["tuning_spent"]["studies"] == 2 and document["tuning_spent"]["trials"] == 4
    assert len(document["tuning_spent"]["final_training_seconds"]) == 2
    assert document["studies"] == [str(path.relative_to(runs_dir())) for path in (rejected, adopted)]
    # the figures of every study lie next to the report and are linked
    for label in ("study1--learning-curves", "study2--grad-norm", "study2--axis-training.learning_rate"):
        assert (report.parent / f"{label}.png").is_file(), label
        assert f"]({label}.png)" in text, label
    assert (report.parent / "learning-curve-data.png").is_file()
    # the texts of the figures come from `configs/tuning.toml`, with every placeholder filled
    texts = read_tuning_figures()
    assert texts["learning-curves"].description in text
    assert texts["axis"].caption.format(key="training.learning_rate") in text
    assert "{" not in text.split("### Figures")[0].split("### Launch record 1:")[1]
    # a nuisance quantity is read as a check of its range, not as a result
    nuisance = texts["axis-nuisance"].description
    assert nuisance in text and texts["axis-scientific"].description not in text
    # the table of a measure reads mean +- std for the three parts of the split
    row = next(
        line
        for line in text.splitlines()
        if line.startswith("| 2 | RMSE against the truth, measured points |")
    )
    assert row.count("+-") == 3


def test_report_of_the_fitted_mechanistic_model(fitted_a: Path, tmp_path: Path) -> None:
    """A is fitted, not trained: one run without spread, the fit instead of the tuning, the recovery claim."""
    report = write_report([fitted_a], directory=tmp_path / "out")
    text = report.read_text()
    assert report.parent.name.endswith("--a_mechanistic--absorption")
    for heading in SECTIONS:
        assert heading in text
    assert "fitted, not trained" in text and "strategy `sequential`" in text
    assert "### Layer 3: recovery of the generating parameters" in text
    assert "Recovers the mechanistic parameters" in text and "less tuned" not in text
    assert "seeds [0]" in text or "the seeds [" in text
    document = json.loads(report.with_suffix(".json").read_text())
    assert document["status"] == {"demonstration": False, "reasons": [], "less_tuned": False}
    assert document["summary"]["runs"] == 1
    assert document["tuning_spent"]["final_training_seconds"]
    assert not any("Calibrated" == c["claim"] and c["verdict"] == NOT_ASSESSABLE for c in document["claims"])


def test_the_claim_verdicts_follow_the_thresholds_of_the_protocol() -> None:
    protocol = default_protocol()
    limit = protocol.claims.reproduction_nrmse

    def entry(value: float) -> dict:
        return {"mean": value, "std": 0.0, "min": value, "max": value, "values": [value]}

    def summary(nrmse: float, speedup: float, share: float, extrap: float = 0.0) -> dict:
        return {
            "observables": {
                "C": {
                    "nrmse_truth": entry(nrmse),
                    "nrmse_curve": entry(0.05),
                    "nrmse_extrap": entry(extrap),
                }
            },
            "evaluation": {
                "surrogate.speed.speedup": entry(speedup),
                "surrogate.violations.share": entry(share),
                "solver.numerical_error.max_difference": entry(0.001),
                "solver.solver_swap.nrmse_truth.C.delta": entry(-0.001),
            },
        }

    good = {c.claim: c.verdict for c in assess("d_neural_ode", summary(limit / 2, 5.0, 0.0, 0.05), protocol)}
    assert good["Reproduces the mechanistic system"] == SUPPORTED
    assert good["Accelerates the simulation"] == NOT_ASSESSABLE
    assert good["Respects the physical structure"] == SUPPORTED
    assert good["Independent of the solver"] == SUPPORTED
    assert good["Extrapolates beyond the sampling window"] == SUPPORTED
    assert good["Calibrated uncertainty"] == NOT_ASSESSABLE  # the intervals were not scored
    assert good["Fits the partially observed output vector"] == NOT_ASSESSABLE  # the data are fully observed
    bad = {c.claim: c.verdict for c in assess("b_simple_nn", summary(limit * 2, 0.5, 0.3, 1.0), protocol)}
    assert bad["Reproduces the mechanistic system"] == NOT_SUPPORTED
    assert bad["Accelerates the simulation"] == NOT_ASSESSABLE
    assert bad["Respects the physical structure"] == NOT_SUPPORTED
    assert bad["Extrapolates beyond the sampling window"] == NOT_SUPPORTED
    assert "Independent of the solver" not in bad  # B has no solver
    # a projection makes the partial observation a claim
    projected = {
        c.claim: c.verdict for c in assess("b_simple_nn", summary(limit / 2, 5.0, 0.0), protocol, "projected")
    }
    assert projected["Fits the partially observed output vector"] == SUPPORTED
    # only A recovers parameters
    assert "Recovers the mechanistic parameters" in {
        c.claim for c in assess("a_mechanistic", summary(0, 1, 0), protocol)
    }


def test_the_solver_claim_needs_the_tolerances_and_the_swap_and_the_calibration_takes_the_ensemble() -> None:
    protocol = default_protocol()
    limit = protocol.claims.solver_difference

    def entry(value: float) -> dict:
        return {"mean": value, "std": 0.0, "min": value, "max": value, "values": [value]}

    def verdicts(difference: float, delta: float, extra: dict | None = None) -> dict[str, str]:
        summary = {
            "observables": {"C": {}},
            "evaluation": {
                "solver.numerical_error.max_difference": entry(difference),
                "solver.numerical_error.e_num": entry(difference / 2),
                "solver.solver_swap.nrmse_truth.C.delta": entry(delta),
            }
            | (extra or {}),
        }
        return {c.claim: c.verdict for c in assess("d_neural_ode", summary, protocol)}

    assert verdicts(limit / 2, limit / 2)["Independent of the solver"] == SUPPORTED
    # the tolerances alone do not make a model independent of its solver: the swap is a claim of its own
    assert verdicts(limit / 2, -limit * 2)["Independent of the solver"] == NOT_SUPPORTED
    assert verdicts(limit * 2, limit / 2)["Independent of the solver"] == NOT_SUPPORTED
    # the calibration is judged on the interval which holds the parameters, not on the first source by name
    level = protocol.uncertainty.nominal_levels[0]
    measurement = {f"uncertainty.measurement.pooled.coverage.{level:g}": entry(level - 0.5)}
    both = measurement | {f"uncertainty.measurement + parameter.pooled.coverage.{level:g}": entry(level)}
    assert verdicts(0.0, 0.0, measurement)["Calibrated uncertainty"] == NOT_SUPPORTED
    assert verdicts(0.0, 0.0, both)["Calibrated uncertainty"] == SUPPORTED


@pytest.mark.real_figures
def test_a_wide_output_vector_is_drawn_and_shown_in_pages(tmp_path: Path) -> None:
    """56 observables: the figures of the report go to further pages, which section 4 shows in order."""
    names = [f"y{k:02d}" for k in range(56)]
    entry = {"mean": 0.2, "std": 0.01, "min": 0.19, "max": 0.21, "values": [0.19, 0.21]}
    summary = {
        "seeds": [1000, 1001],
        "observables": {name: {"nrmse_truth": entry} for name in names},
        "evaluation": {
            f"{part}.observables.{name}.nrmse_truth": entry for part in ("train", "valid") for name in names
        },
    }
    runs = []
    for seed in SEEDS:
        run = tmp_path / f"run{seed}"
        run.mkdir()
        measures = {"nrmse_truth": 0.2, "nrmse_curve": 0.3, "skill_data": 0.9}
        record = {"test": {"observables": dict.fromkeys(names, measures)}}
        (run / "metrics.json").write_text(json.dumps(record))
        runs.append(run)
    folder = tmp_path / "report"
    folder.mkdir()
    # the runs here are stubs without a model: the extra simulations of the extrapolation are left out
    figures = summary_report._evaluation_figures(
        folder, runs, summary, default_protocol(), extrapolation=False
    )

    pages = [figure.file for figure in figures]
    assert pages == [
        "splits.png",
        "splits-02.png",
        "splits-03.png",
        "seed-spread.png",
        "seed-spread-02.png",
        "seed-spread-03.png",
        "domain-comparison.png",
        "domain-comparison-02.png",
        "domain-comparison-03.png",
    ]
    for figure in figures:
        found = re.search(r"-(\d{2})\.png$", figure.file)
        page = int(found[1]) if found else 1
        # how to read a figure is told once, below its first page
        assert (page == 1) == bool(figure.description), figure.file
        assert page == 1 or figure.title.endswith(f", page {page}"), figure.file
    # every panel of a page is as large as a panel of two observables, not a sliver of one wide row
    first, last = (Image.open(folder / name) for name in ("splits.png", "splits-03.png"))
    assert first.size[0] < 4000 and last.size[1] == first.size[1]


@pytest.mark.parametrize("regime", ["noise_free", "noisy"])
def test_reference_reports(lotka_config: DataConfig, runs: Path, regime: str) -> None:
    """A synthetic reference neither estimates parameters nor fits an error model."""
    run = reference_run(with_regime(lotka_config, regime))
    evaluate(run)
    record = json.loads((run / "metrics.json").read_text())["evaluation"]
    info = record["information"]
    assert info["error_parameters"] == info["model_parameters"] == 0
    assert info["fixed_parameters"] == len(lotka_config.parameters)
    assert "k" not in info and "aic" not in info
    assert (record["uncertainty"] is None) == (regime == "noise_free")
    assert "AIC" not in (run / "metrics.tsv").read_text().splitlines()[0]
    write_report([run], directory=runs / "reports")
    for report in [run / "report.md", *list((runs / "reports").glob("*/report.md"))]:
        text = report.read_text()
        assert "AIC" not in text and "tmax" not in text
