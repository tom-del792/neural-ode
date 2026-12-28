"""The data files of a run: what they hold, their hash and what a wrong value says."""

import dataclasses
from pathlib import Path

import pytest

from hybridode.data.config import (
    ConfigError,
    DataConfig,
    override_data_config,
    parse_data_config,
    read_data_config,
    with_regime,
    with_vary_parameters,
)
from hybridode.data.overview import system_overview
from tests.conftest import DATA, SYSTEMS, write_data


def test_the_configs_are_six_flat_files() -> None:
    assert sorted(path.name for path in DATA.iterdir()) == sorted(
        [*(f"{name}.toml" for name in SYSTEMS), "network.toml", "tuning.toml", "evaluation.toml"]
    )


@pytest.mark.parametrize("name", SYSTEMS)
@pytest.mark.parametrize("vary", [False, True])
def test_data_of_the_repository(name: str, vary: bool) -> None:
    config = with_vary_parameters(read_data_config(DATA / f"{name}.toml"), vary)
    assert config.name == name and config.vary_parameters is vary
    assert config.input_names == (*config.initial, *config.covariates, *config.varying_parameters)
    assert len(config.input_distributions) == len(config.input_names) > 0
    assert config.regime in ("noise_free", "noisy") and config.observed in ("full", "projected")
    assert config.observables and config.measured_names
    # a quantity is a known input or a fitted parameter, never both, and every parameter is one of them
    assert not set(config.varying_parameters) & set(config.fit_parameters)
    assert set(config.varying_parameters) | set(config.fit_parameters) == set(config.parameters)
    # the same file is read again from its own text
    assert parse_data_config(config.text, DATA, name).data_hash() == config.data_hash()


def test_cumulative_observables(tmp_path: Path) -> None:
    """An observable which only accumulates is marked in the data file; the data do not depend on it."""
    config = read_data_config(DATA / "apixaban.toml")
    cumulative = {name for name, observable in config.observables.items() if observable.cumulative}
    assert cumulative == {name for name in config.observables if name.startswith(("Aurine", "Afeces"))}
    assert not any(read_data_config(DATA / "absorption.toml").observables[n].cumulative for n in ("C", "E"))
    base = write_data(tmp_path)
    marked = tmp_path / "marked.toml"
    marked.write_text(base.read_text().replace("[observables.E]", "[observables.E]\ncumulative = true"))
    assert read_data_config(marked).observables["E"].cumulative
    assert read_data_config(marked).data_hash() == read_data_config(base).data_hash()


def test_split_and_numerics_of_the_data_file(tmp_path: Path) -> None:
    """The split and the solver are tables of the data file, read once for every model of the case."""
    config = read_data_config(write_data(tmp_path, test_fraction=0.1))
    assert (config.validation_fraction, config.test_fraction, config.split_seed) == (0.2, 0.1, 0)
    assert config.numerics.solver == (1e-4, 1e-6, 4096)
    # the split has a seed of its own, which the data seed does not move
    path = write_data(tmp_path)
    text = (
        path.read_text()
        .replace("\nseed = 0\n", "\nseed = 3\n")
        .replace("seed = 0  # of the random", "seed = 5  # of the random")
    )
    path.write_text(text)
    other = read_data_config(path)
    assert (other.seed, other.split_seed) == (3, 5)


def test_override_of_the_numerics(tmp_path: Path) -> None:
    config = read_data_config(write_data(tmp_path))
    other = override_data_config(config, {"numerics.rtol": 1e-3, "numerics.max_steps": 7})
    assert other.numerics.solver == (1e-3, 1e-6, 7)
    # the data do not depend on the solver of the models, so the dataset is the same
    assert other.data_hash() == config.data_hash()
    assert other.model == config.model and other.n_subjects == config.n_subjects
    (tmp_path / "other.toml").write_text(other.text)
    assert read_data_config(tmp_path / "other.toml").numerics == other.numerics
    with pytest.raises(ConfigError, match="rtol"):
        override_data_config(config, {"numerics.rtol": 0.0})
    with pytest.raises(ConfigError, match="numerics"):
        override_data_config(config, {"split.seed": 1})


def test_regime_and_observed_vector_are_part_of_the_data(tmp_path: Path) -> None:
    """The noise-free and the noisy data are two datasets, the full vector and its projection too."""
    base = read_data_config(write_data(tmp_path))
    noise_free = read_data_config(write_data(tmp_path, regime='"noise_free"'))
    projected = read_data_config(write_data(tmp_path, observed='"projected"'))
    assert (base.regime, noise_free.regime, projected.observed) == ("noisy", "noise_free", "projected")
    assert len({base.data_hash(), noise_free.data_hash(), projected.data_hash()}) == 3
    # a change in code counts as well as one in the text
    assert dataclasses.replace(base, regime="noise_free").data_hash() == noise_free.data_hash()
    # the noise of the regime `noise_free` is zero and no value is dropped, the other noise is not used
    assert noise_free.missing == 0.0 and base.missing == base.missing_fraction > 0
    for names in (noise_free.measured_names, base.measured_names):
        additive, proportional = noise_free.noise(names)
        assert not additive.any() and not proportional.any()
    assert base.noise(base.measured_names)[0].min() > 0


def test_data_hash(tmp_path: Path) -> None:
    base = read_data_config(write_data(tmp_path)).data_hash()
    # the seed and the population change the data, a comment does not
    assert read_data_config(write_data(tmp_path, seed=1)).data_hash() != base
    assert read_data_config(write_data(tmp_path, n_subjects=5)).data_hash() != base
    # so do the parts of the split, which are part of the dataset
    assert read_data_config(write_data(tmp_path, test_fraction=0.1)).data_hash() != base
    path = write_data(tmp_path)
    path.write_text("# a comment\n" + path.read_text())
    assert read_data_config(path).data_hash() == base


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"times": "[0, 10, 10]"}, "increasing"),
        ({"rtol": 0.0}, "rtol and atol"),
        ({"validation_fraction": 1.0}, "validation_fraction"),
        ({"test_fraction": 1.0}, "test_fraction"),
        ({"validation_fraction": 0.6, "test_fraction": 0.4}, "leave patients"),
        ({"n_subjects": 1}, "n_subjects"),
        ({"regime": '"clean"'}, "regime"),
        ({"observed": '"all"'}, "observed"),
    ],
)
def test_data_errors(tmp_path: Path, values: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        read_data_config(write_data(tmp_path, **values))


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            "[parameters.ka]",
            "[initial.ka]\ndistribution = 'choice'\nvalues = [1.0]\n\n[parameters.ka]",
            "both",
        ),
        ('role = "derived"', 'role = "rate"', "role"),
        ("additive = 0.005", "additive = -0.005", "non-negative"),
        ("\nregime = ", "\nregime_ = ", "regime"),
    ],
)
def test_data_file_errors(tmp_path: Path, old: str, new: str, message: str) -> None:
    path = write_data(tmp_path)
    assert old in path.read_text()
    path.write_text(path.read_text().replace(old, new, 1))
    with pytest.raises(ConfigError, match=message):
        read_data_config(path)


def test_the_projection_must_leave_an_observable(tmp_path: Path) -> None:
    path = write_data(tmp_path, observed='"projected"')
    text = path.read_text()
    for name in ("C", "Aelim", "E"):  # `Agut` is not projected in the file
        text = text.replace(f"[observables.{name}]", f"[observables.{name}]\nprojected = false")
    path.write_text(text)
    with pytest.raises(ConfigError, match="leaves no observable"):
        read_data_config(path)


def test_missing_model_file(tmp_path: Path) -> None:
    path = write_data(tmp_path)
    path.write_text(path.read_text().replace("absorption.xml", "nothing.xml"))
    with pytest.raises(ConfigError, match="does not exist"):
        read_data_config(path).model.sbml_path()


def test_times_as_range(tmp_path: Path) -> None:
    """`times` is a list, or `{ start, stop, step }` with both ends included."""
    config = read_data_config(write_data(tmp_path, times="{ start = 0, stop = 10, step = 2.5 }"))
    assert config.times == (0.0, 2.5, 5.0, 7.5, 10.0)
    with pytest.raises(ConfigError, match="step"):
        read_data_config(write_data(tmp_path, times="{ start = 0, stop = 10, step = 3 }"))


def test_a_regime_set_in_code_is_in_the_text_of_the_configuration(tmp_path: Path) -> None:
    """A run copies the text: read again, it gives the dataset of the configuration it came from."""
    base = read_data_config(write_data(tmp_path))
    changed = with_regime(base, "noise_free")
    again = parse_data_config(changed.text, tmp_path)
    assert (changed.regime, again.regime) == ("noise_free", "noise_free")
    assert again.data_hash() == changed.data_hash() != base.data_hash()
    with pytest.raises(ConfigError, match="regime"):
        with_regime(base, "clean")


def test_the_parameters_vary_or_are_fitted(tmp_path: Path) -> None:
    """`vary_parameters` decides between a known input of every model and a parameter of the fit of A."""
    fixed = read_data_config(write_data(tmp_path))
    varying = read_data_config(write_data(tmp_path, vary_parameters="true"))
    assert not fixed.vary_parameters and varying.vary_parameters
    assert set(fixed.fit_parameters) == set(fixed.parameters) and not fixed.varying_parameters
    assert set(varying.varying_parameters) == set(varying.parameters) and not varying.fit_parameters
    assert varying.parameter_names == tuple(varying.parameters) and not fixed.parameter_names
    # the data differ, and the code and the text agree
    assert fixed.data_hash() != varying.data_hash()
    changed = with_vary_parameters(fixed, True)
    assert changed.vary_parameters and changed.data_hash() == varying.data_hash()
    assert parse_data_config(changed.text, tmp_path).vary_parameters
    # the bounds of the fit are no part of the data of a fit, nor are the distributions while nothing varies
    bounds = tmp_path / "bounds.toml"
    bounds.write_text(write_data(tmp_path).read_text().replace("upper = 25.0", "upper = 30.0"))
    assert read_data_config(bounds).data_hash() == fixed.data_hash()
    bounds.write_text(write_data(tmp_path).read_text().replace("high = 15.0", "high = 16.0"))
    assert read_data_config(bounds).data_hash() == fixed.data_hash()
    bounds.write_text(bounds.read_text().replace("vary_parameters = false", "vary_parameters = true"))
    assert read_data_config(bounds).data_hash() != varying.data_hash()


def test_a_parameter_without_a_distribution_is_always_fitted(tmp_path: Path) -> None:
    path = write_data(tmp_path, vary_parameters="true")
    text = path.read_text().replace('distribution = "uniform"\nlow = 0.5\nhigh = 2.0\n', "")
    path.write_text(text)
    config = read_data_config(path)
    assert tuple(config.fit_parameters) == ("Emax",) and "Emax" not in config.input_names
    assert config.input_names == ("Agut", "ka", "CL", "Vplasma", "EC50")


def test_covariates_always_vary_and_are_inputs(tmp_path: Path) -> None:
    path = write_data(tmp_path)
    path.write_text(
        path.read_text() + '\n[covariates.BW]\ndistribution = "uniform"\nlow = 50.0\nhigh = 110.0\n'
    )
    config = read_data_config(path)
    assert not config.vary_parameters and config.input_names == ("Agut", "BW")
    assert config.input_distributions[1].low == 50.0
    # a covariate does not change what the fit adjusts, and it is part of the data
    assert config.fit_parameters == read_data_config(write_data(tmp_path)).fit_parameters
    assert config.data_hash() != read_data_config(write_data(tmp_path)).data_hash()


def test_the_regime_studies_needs_the_studies_table(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"needs a \[studies\] table"):
        read_data_config(write_data(tmp_path, regime='"studies"'))
    with pytest.raises(ConfigError, match=r"needs a \[studies\] table"):
        with_regime(read_data_config(write_data(tmp_path)), "studies")
    # the file of apixaban has one, and the regime is read without the studies themselves
    apixaban = read_data_config(DATA / "apixaban.toml")
    studies = with_regime(apixaban, "studies")
    assert studies.regime == "studies" and studies.missing == 0.0 and not studies.noise(["PT"])[0].any()
    assert studies.data_hash() not in (apixaban.data_hash(), with_regime(apixaban, "noise_free").data_hash())
    assert parse_data_config(studies.text, DATA, "apixaban.toml").regime == "studies"
    assert with_regime(studies, "noisy").text.count("[studies.") == studies.text.count("[studies.") > 0
    from hybridode.data.dataset import generate_data

    with pytest.raises(ConfigError, match="no synthetic data"):
        generate_data(studies)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("vary_parameters = false", "vary_parameters = 1", "vary_parameters"),
        ("lower = 0.001\n", "", "lower"),
        ("lower = 0.001", "lower = 0.6", "lower must be below upper"),
        ("start = 0.1", "start = 9.0", "start must be between"),
        (
            "[parameters.ka]",
            "[covariates.ka]\ndistribution = 'choice'\nvalues = [1.0]\n\n[parameters.ka]",
            "both",
        ),
    ],
)
def test_parameter_errors(tmp_path: Path, old: str, new: str, message: str) -> None:
    path = write_data(tmp_path)
    assert old in path.read_text()
    path.write_text(path.read_text().replace(old, new, 1))
    with pytest.raises(ConfigError, match=message):
        read_data_config(path)


def test_only_the_solver_of_the_generator_changes_the_hash(lotka_config: DataConfig) -> None:
    """The solver of the predictions is no part of the dataset."""
    data = with_regime(lotka_config, "noise_free")
    assert dataclasses.replace(data, generator_solver="Dopri5").data_hash() != data.data_hash()
    assert (
        dataclasses.replace(
            data, numerics=dataclasses.replace(data.numerics, mechanistic_solver="Dopri5")
        ).data_hash()
        == data.data_hash()
    )
    assert "Prey population" in system_overview(data)
