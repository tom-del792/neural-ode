"""The evaluation of a run: information criteria, the summary over seeds, and variant A."""

import json
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hybridode.data.config import DataConfig
from hybridode.data.dataset import SyntheticData
from hybridode.data.io import dataset, dataset_path, save_data
from hybridode.evaluation.evaluate import evaluate, find_mechanistic
from hybridode.evaluation.information import fit_error_model, information_criteria, mean_nll, sigma_of
from hybridode.evaluation.summary import summarize
from hybridode.setup.config import LearningConfig
from hybridode.setup.variants.a_mechanistic import MechanisticModel
from hybridode.tuning.train import train


def test_error_model_and_information_criteria(small_synthetic: SyntheticData) -> None:
    """The error model is recovered from the residuals, and the criteria follow their formulas."""
    rng = np.random.default_rng(0)
    truth = small_synthetic.y_clean
    sigma = 0.02 + 0.1 * np.abs(truth)
    noisy = replace(
        small_synthetic,
        y=truth + sigma * rng.standard_normal(truth.shape),
        mask=np.ones_like(small_synthetic.mask),
    )
    additive, proportional = fit_error_model(truth, noisy)
    np.testing.assert_allclose(additive, 0.02, rtol=0.25)
    np.testing.assert_allclose(proportional, 0.1, rtol=0.15)
    nll = mean_nll(truth, noisy, additive, proportional)
    assert set(nll) == {"all", *small_synthetic.y_names} and np.isfinite(nll["all"])
    info = information_criteria(truth, noisy, additive, proportional, n_weights=100)
    assert (info["k"], info["n_fit"], info["n_subjects"]) == (
        100 + 2 * truth.shape[-1],
        truth.size,
        len(truth),
    )
    np.testing.assert_allclose(info["log_likelihood"], -nll["all"] * truth.size, rtol=1e-9)
    np.testing.assert_allclose(info["aic"], 2 * info["k"] - 2 * info["log_likelihood"])
    np.testing.assert_allclose(info["bic"], info["k"] * np.log(truth.size) - 2 * info["log_likelihood"])
    np.testing.assert_allclose(sigma_of(np.array([-2.0]), np.array([0.1]), np.array([0.5])), 1.1)
    # a worse prediction has a lower likelihood under the same error model
    worse = information_criteria(truth * 1.5, noisy, additive, proportional, 100)
    assert worse["aic"] > info["aic"]


def test_the_three_versions_of_the_information_criteria(small_synthetic: SyntheticData) -> None:
    """AIC_fit is n ln(MSE) plus the penalty, AIC_sd the squared residuals over the known sd plus it."""
    truth = small_synthetic.y_clean
    sd = 0.02 + 0.1 * np.abs(truth)
    rng = np.random.default_rng(1)
    noisy = replace(small_synthetic, y=truth + sd * rng.standard_normal(truth.shape))
    additive, proportional = fit_error_model(truth, noisy)
    info = information_criteria(truth, noisy, additive, proportional, n_weights=50, sd=sd)
    mask = noisy.mask
    n, residual = int(mask.sum()), (noisy.y - truth)[mask]
    np.testing.assert_allclose(info["aic_fit"], n * np.log(np.mean(residual**2)) + 100)
    np.testing.assert_allclose(info["bic_fit"], n * np.log(np.mean(residual**2)) + 50 * np.log(n))
    chi2 = float(np.sum((residual / sd[mask]) ** 2))
    np.testing.assert_allclose(info["aic_sd"], chi2 + 100)
    np.testing.assert_allclose(info["bic_sd"], chi2 + 50 * np.log(n))
    # for the true error model the squared residuals over the sd are about one per measurement
    assert chi2 / n == pytest.approx(1.0, rel=0.1)
    assert "aic_sd" not in information_criteria(truth, noisy, additive, proportional, 50)


def test_information_criteria_without_noise(small_synthetic: SyntheticData) -> None:
    """Without noise the standard deviation is zero: AIC_sd and BIC_sd are nan, the others finite."""
    truth = small_synthetic.y_clean
    exact = replace(small_synthetic, y=truth)
    prediction = truth * 1.01
    additive, proportional = fit_error_model(prediction, exact)
    with np.errstate(all="raise"):
        info = information_criteria(prediction, exact, additive, proportional, 50, sd=np.zeros_like(truth))
    assert np.isnan(info["aic_sd"]) and np.isnan(info["bic_sd"])
    assert all(np.isfinite(info[key]) for key in ("aic", "bic", "aic_fit", "bic_fit"))


def _seed_runs(small_config: DataConfig, tiny: LearningConfig, seeds: tuple[int, ...]) -> list[Path]:
    runs = []
    for seed in seeds:
        learning = replace(tiny, training=replace(tiny.training, seed=seed))
        runs.append(train(small_config, learning, variant="b_simple_nn"))
        evaluate(runs[-1])
    return runs


def test_summary_over_seeds(small_config: DataConfig, tiny: LearningConfig) -> None:
    """The final numbers are the mean and the spread over runs with fresh seeds, on the test patients."""
    runs = _seed_runs(small_config, tiny, (100, 101, 102))
    result = summarize(runs)
    assert result["seeds"] == [100, 101, 102] and result["runs"] == 3 and result["n_subjects"] == 10
    rmse = result["observables"]["C"]["rmse_truth"]
    values = [
        json.loads((run / "metrics.json").read_text())["test"]["observables"]["C"]["rmse_truth"]
        for run in runs
    ]
    np.testing.assert_allclose(
        [rmse["mean"], rmse["std"], rmse["min"], rmse["max"]],
        [np.mean(values), np.std(values, ddof=1), min(values), max(values)],
    )
    assert rmse["std"] > 0 and "fold.gmfe" in result["observables"]["E"]
    # the numbers which `evaluate` added next to the test measures, by their path
    for path in ("train.observables.C.rmse_data", "valid.observables.E.nrmse_truth", "information.aic"):
        assert result["evaluation"][path]["std"] > 0, path
    assert "runtime.gradient_seconds_per_batch" in result["evaluation"]
    with pytest.raises(ValueError, match="at least two"):
        summarize(runs[:1])
    with pytest.raises(ValueError, match="twice"):
        summarize([runs[0], runs[0]])


def test_summary_needs_evaluated_runs_of_one_configuration(
    small_config: DataConfig, tiny: LearningConfig
) -> None:
    (first,) = _seed_runs(small_config, tiny, (1,))
    other = train(
        small_config,
        replace(tiny, name="other", training=replace(tiny.training, seed=3)),
        variant="b_simple_nn",
    )
    evaluate(other)
    with pytest.raises(ValueError, match="network"):
        summarize([first, other])
    unevaluated = train(
        small_config,
        replace(tiny, training=replace(tiny.training, seed=4)),
        variant="b_simple_nn",
    )
    with pytest.raises(ValueError, match="not been evaluated"):
        summarize([first, unevaluated])


#: what every evaluation writes, for every variant
REPORT_FILES = {
    "report.md",
    "metrics.json",
    "metrics.tsv",
    "metrics_observables.tsv",
    "metrics_mappings.tsv",
    "goodness_of_fit.png",
    "bland_altman.png",
    "residual_boxplot.png",
    "curves.png",
    "test_fits.png",
    "curve_parity.png",
    "error_over_time.png",
    "error_by_input.png",
    "calibration.png",
    "pkpd_parity.png",
    "extremes.png",
    "scans.png",
    "interval_calibration.png",
}


#: the measures of layers 1 and 2 which every observable has a value of
MEASURES = (
    "rmse_data",
    "mae_data",
    "rmse_truth",
    "nrmse_truth",
    "r2_truth",
    "nrmse_curve",
    "auc_rel_error",
    "cmax_rel_error",
    "tmax_error",
    "rmse_extrap",
    "nrmse_extrap",
    "nll",
    "coverage_1sd",
)


def test_the_predictor_with_the_generating_values_gives_the_truth(
    small_config: DataConfig, small_synthetic: SyntheticData
) -> None:
    """Nothing fitted: the ODE system with the inputs of the patients is the model which made the data."""
    model = MechanisticModel.create(small_config, small_synthetic, {})
    predict = jax.jit(lambda times, x: model.predict(times, x))
    prediction = np.asarray(predict(jnp.asarray(small_synthetic.times), jnp.asarray(small_synthetic.x)))
    assert prediction.shape == small_synthetic.y_clean.shape
    tolerance = 1e-3 * np.abs(small_synthetic.y_clean).max(axis=(0, 1))
    assert np.all(np.abs(prediction - small_synthetic.y_clean).max(axis=(0, 1)) < tolerance)


def test_a_fitted_parameter_is_no_column(small_config: DataConfig, small_synthetic: SyntheticData) -> None:
    """A fitted parameter is no column of `x`; its estimate changes the prediction."""
    assert "Vplasma" not in small_synthetic.x_names and "CL" not in small_synthetic.x_names
    model = MechanisticModel.create(small_config, small_synthetic, {"Vplasma": 5.0})
    other = MechanisticModel.create(small_config, small_synthetic, {"Vplasma": 10.0})
    times = jnp.asarray(small_synthetic.times)
    x = jnp.asarray(small_synthetic.x[:3])
    assert not np.allclose(model.predict(times, x), other.predict(times, x))
    # an initial value is a column of the patient and changes the prediction
    column = small_synthetic.x_names.index("Agut")
    shifted = np.array(small_synthetic.x[:3])
    shifted[:, column] *= 2.0
    assert not np.allclose(model.predict(times, x), model.predict(times, jnp.asarray(shifted)))


def test_variant_a_is_evaluated_like_the_others(fitted_a: Path) -> None:
    run = fitted_a
    result = json.loads((run / "metrics.json").read_text())["test"]
    assert REPORT_FILES <= {path.name for path in run.iterdir()}
    for name, values in result["observables"].items():
        for key in MEASURES:
            assert np.isfinite(values[key]), (name, key)
        assert np.isfinite(values["fold"]["gmfe"]) and values["fold"]["gmfe"] >= 1.0
        # A is the comparator: there is no skill against itself
        assert "skill_truth_mechanistic" not in values
    record = json.loads((run / "metrics.json").read_text())["evaluation"]
    information = record["information"]
    # k: the fitted parameters and the two parameters of the error model of every observable
    assert information["k"] == 5 + 2 * len(result["observables"])
    assert all(np.isfinite(information[key]) for key in ("aic", "bic", "aic_fit", "bic_fit", "aic_sd"))
    assert record["solver"] is None and record["runtime"]["gradient_seconds_per_batch"] > 0
    text = (run / "report.md").read_text()
    assert "fitted, not trained" in text and "no network" in text
    # the recovery of the generating values and the sources of the intervals, which a run of A states
    found = record["recovery"]
    assert found["e_kappa"] >= 0 and 0 <= found["q"] <= 1 and len(found["parameters"]) == 5
    assert "Recovery of the generating parameters" in text and "recovery rate Q" in text
    assert set(record["uncertainty"]) == {"measurement", "measurement + parameter"}
    pooled = {source: scores["pooled"] for source, scores in record["uncertainty"].items()}
    assert all(np.isfinite(entry["nll"]) and np.isfinite(entry["crps"]) for entry in pooled.values())
    assert pooled["measurement + parameter"]["width"]["0.9"] >= pooled["measurement"]["width"]["0.9"]
    assert "source of the uncertainty: measurement + parameter" in text
    # A is no surrogate of itself
    assert record["surrogate"] is None and "speed_accuracy.png" not in {path.name for path in run.iterdir()}


def test_the_others_are_scored_against_the_fitted_mechanistic_model(
    small_config: DataConfig, fitted_a: Path, run: Path
) -> None:
    assert find_mechanistic(small_config, json.loads((run / "run.json").read_text())) == fitted_a
    result = evaluate(run)["observables"]
    for name, values in result.items():
        assert np.isfinite(values["skill_truth_mechanistic"]), name
        assert values["skill_truth_mechanistic"] == pytest.approx(
            1 - values["rmse_truth"] / values["rmse_truth_mechanistic"]
        )
    assert "skill against the fitted mechanistic model" in (run / "report.md").read_text()
    # the surrogate against the model it approximates: its speed and its physics, with the figures
    surrogate = json.loads((run / "metrics.json").read_text())["evaluation"]["surrogate"]
    assert surrogate["speed"]["speedup"] == pytest.approx(
        surrogate["speed"]["mechanistic_seconds_per_patient"] / surrogate["speed"]["seconds_per_patient"]
    )
    balance = surrogate["mass_balance"]
    assert balance["applicable"] and balance["truth_max_relative"] < 1e-4
    assert 0 <= surrogate["violations"]["share"] <= 1
    assert {"speed_accuracy.png", "interval_calibration.png"} <= {path.name for path in run.iterdir()}
    assert (run / "violations.png").is_file() == (surrogate["violations"]["patients"] > 0)
    text = (run / "report.md").read_text()
    assert (
        "Surrogate against the mechanistic model" in text and "source of the uncertainty: measurement" in text
    )
    # the same fit given by its directory
    again = evaluate(run, mechanistic=fitted_a)["observables"]["C"]
    # compared as text: a measure which does not apply is nan, which is not equal to itself
    assert json.dumps(again, sort_keys=True) == json.dumps(result["C"], sort_keys=True)


def test_evaluate_on_the_test_patients(run: Path) -> None:
    """The final evaluation adds the test patients to the metrics and writes their figures."""
    first = json.loads((run / "metrics.json").read_text())
    test = evaluate(run)
    assert (test["split"], test["n_subjects"]) == ("test", 10)
    assert all(test["observables"][name]["r2_truth"] > 0.6 for name in ("C", "E"))
    metrics = json.loads((run / "metrics.json").read_text())
    # compared as text, because a measure which does not apply is nan, which is not equal to itself
    assert json.dumps(metrics["test"], sort_keys=True) == json.dumps(test, sort_keys=True)
    assert {part: metrics[part] for part in ("train", "valid", "error_model", "gap")} == first
    # the tables are the format of the mechanistic baseline: a row per part of the split, measured points
    table = (run / "metrics.tsv").read_text(encoding="utf-8").splitlines()
    assert [row.split("\t")[0] for row in table] == ["kind", "training", "validation", "test"]
    assert {"RMSE", "RMSE_w", "GMFE", "AIC", "AIC_sd", "RMSE_truth"} <= set(table[0].split("\t"))
    assert {"aic", "aic_fit", "aic_sd", "bic_sd"} <= set(metrics["evaluation"]["information"])
    assert {
        "test_fits.png",
        "curve_parity.png",
        "goodness_of_fit.png",
        "bland_altman.png",
        "residual_boxplot.png",
        "curves.png",
        "error_over_time.png",
        "error_by_input.png",
        "calibration.png",
        "pkpd_parity.png",
        "extremes.png",
        "scans.png",
        "metrics.tsv",
        "metrics_observables.tsv",
        "metrics_mappings.tsv",
        "report.md",
    } <= {path.name for path in run.iterdir()}


def test_evaluation_report(evaluated_run: Path, small_config: DataConfig) -> None:
    """The evaluation measures every split in one format and writes a report with the definitions."""
    run = evaluated_run
    metrics = json.loads((run / "metrics.json").read_text())
    test = metrics["test"]
    # without a fit of A there is no skill against it
    assert "skill_truth_mechanistic" not in test["observables"]["C"]
    for part in ("train", "valid"):
        assert metrics["evaluation"][part]["split"] == part
    for split in (test, metrics["evaluation"]["train"], metrics["evaluation"]["valid"]):
        for name in ("C", "E"):
            values = split["observables"][name]
            assert {
                "mae_data",
                "fold",
                "coverage_1sd",
                "auc_rel_error",
                "cmax_rel_error",
                "tmax_error",
            } <= set(values)
            assert {"negative_share", "nll", "rmse_data_oracle", "skill_data"} <= set(values)
            assert {"rmse_curve", "r2_curve", "nrmse_curve", "mae_curve"} <= set(values)
            # nothing beats the model which generated the data on the data, up to the noise of the sample
            assert values["skill_data"] < 0.05
    # the normalized error relates to the spread of the population, the same number in every part of the split
    for name in ("C", "E"):
        stds = {
            split["observables"][name]["truth_std"]
            for split in (test, *(metrics["evaluation"][p] for p in ("train", "valid")))
        }
        assert len(stds) == 1
        values = metrics["valid"]["observables"][name]
        assert values["nrmse_truth"] == pytest.approx(values["rmse_truth"] / stds.pop())
    information = metrics["evaluation"]["information"]
    assert information["n_subjects"] == 28 and information["k"] > 100
    assert information["aic"] == pytest.approx(2 * information["k"] - 2 * information["log_likelihood"])
    assert set(information["error_model"]) == set(small_config.observables) and information["floors"]["C"] > 0
    text = (run / "report.md").read_text()
    for part in (
        "## C",
        "## E",
        "## Information criteria",
        "## Definitions",
        "does not hold",
        "## Structure of the prediction",
        "hidden state",
        "Left out on purpose",
        "| train (optimistic) | valid (optimistic) | test |",
    ):
        assert part in text
    assert "optimistic" in text
    parts = (metrics["evaluation"]["train"], metrics["evaluation"]["valid"], test)
    assert [split["optimistic"] for split in parts] == [True, True, False]
    # the checks of the structure apply where they can: the concentration is zero at the dose, and the
    # amount eliminated is cumulative, so only it has the row of the decrease in the report
    for name in ("C", "E"):
        assert {"before_dose_share", "decrease_share"} <= set(test["observables"][name])
    assert 0 <= test["observables"]["C"]["before_dose_share"] <= 1
    assert "share of patients with a prediction above the floor at the dose" in text
    assert "share of patients whose cumulative amount decreases" in text
    assert np.isfinite(test["observables"]["Aelim"]["decrease_share"])
    assert "decrease_share" not in test["observables"]["C"] or np.isnan(
        test["observables"]["C"]["decrease_share"]
    )


def test_training_does_not_touch_the_test_patients(small_config: DataConfig, tiny: LearningConfig) -> None:
    """The measurements of the test patients are not finite, and still the training and the diagnosis are."""
    synthetic = dataset(small_config)
    test = synthetic.split == "test"
    y, y_clean = synthetic.y.copy(), synthetic.y_clean.copy()
    y[test], y_clean[test] = np.nan, np.nan
    save_data(dataset_path(small_config), replace(synthetic, y=y, y_clean=y_clean))
    run = train(small_config, tiny, variant="b_simple_nn")
    metrics = json.loads((run / "metrics.json").read_text())
    for part in ("train", "valid"):
        assert np.isfinite(metrics[part]["observables"]["C"]["rmse_truth"])
    assert np.isnan(evaluate(run)["observables"]["C"]["rmse_truth"])
