"""The three systems of `configs/`: absorption, Lotka-Volterra and apixaban.

The Lotka-Volterra model is compared with its ODE solved by scipy. The ids of the apixaban data exist in the
pinned model, which is downloaded once.
"""

import dataclasses
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from hybridode.data.config import read_data_config, with_vary_parameters
from hybridode.data.dataset import generate_data
from hybridode.data.simulate import mechanistic_model, simulate_data
from tests.conftest import DATA, write_data


def test_absorption_data() -> None:
    config = read_data_config(DATA / "absorption.toml")
    assert tuple(config.initial) == ("Agut",)
    # the parameters are the same for every trajectory unless `vary_parameters` is set
    assert config.input_names == ("Agut",) and not config.vary_parameters
    assert tuple(config.fit_parameters) == ("ka", "CL", "Vplasma", "Emax", "EC50")
    varying = with_vary_parameters(config, True)
    assert (
        varying.input_names == ("Agut", "ka", "CL", "Vplasma", "Emax", "EC50") and not varying.fit_parameters
    )
    assert tuple(config.observables) == ("Agut", "C", "Aelim", "E")
    assert config.model.sbml_path().name == "absorption.xml"
    # the loguniform inputs are positive and seen as logarithm by the network, the uniform `Emax` is not
    assert [d.log for d in varying.input_distributions] == [True, True, True, True, False, True]
    assert [d.log for d in config.input_distributions] == [True]
    # the full vector is every observable, the projection leaves out the absorption compartment
    assert config.full_names == tuple(config.observables)
    assert dataclasses.replace(config, observed="projected").measured_names == ("C", "Aelim", "E")
    assert [config.observables[n].role for n in config.observables] == ["state", "state", "state", "derived"]


def test_the_cases_follow_the_system_configs() -> None:
    """The sizes, times and ranges of the three system configurations in `configs/`."""
    lv = read_data_config(DATA / "lotka_volterra.toml")
    assert (lv.n_subjects, len(lv.times), lv.times[-1], lv.missing_fraction) == (512, 81, 20.0, 0.0)
    assert lv.input_names == ("y1", "y2") and tuple(lv.parameters) == ("alpha", "beta", "gamma", "delta")
    assert with_vary_parameters(lv, True).input_names == ("y1", "y2", "alpha", "beta", "gamma", "delta")
    assert (lv.initial["y1"].low, lv.initial["y1"].high) == (0.2, 5.0)
    assert (lv.parameters["delta"].distribution.low, lv.parameters["delta"].distribution.high) == (0.8, 3.0)
    assert {(p.bounds.lower, p.bounds.upper, p.bounds.stage) for p in lv.parameters.values()} == {
        (0.2, 5.0, "")
    }
    assert [(o.additive, o.proportional) for o in lv.observables.values()] == [(0.1, 0.0), (0.1, 0.0)]

    absorption = read_data_config(DATA / "absorption.toml")
    assert (absorption.n_subjects, len(absorption.times), absorption.times[-1]) == (512, 241, 240.0)
    assert absorption.missing_fraction == 0.1
    assert (absorption.initial["Agut"].low, absorption.initial["Agut"].high) == (1.0, 50.0)
    assert {
        name: (p.bounds.lower, p.bounds.upper, p.bounds.stage) for name, p in absorption.parameters.items()
    } == {
        "ka": (0.001, 0.5, "PK"),
        "CL": (0.005, 2.0, "PK"),
        "Vplasma": (1.0, 25.0, "PK"),
        "Emax": (0.1, 5.0, "PD"),
        "EC50": (0.05, 5.0, "PD"),
    }
    assert all(absorption.observables[n].proportional == 0.05 for n in absorption.observables)
    assert absorption.observables["E"].role == "derived"

    apixaban = read_data_config(DATA / "apixaban.toml")
    assert (apixaban.n_subjects, len(apixaban.times), apixaban.times[-1]) == (256, 1441, 1440.0)
    assert apixaban.initial["PODOSE_api"].values == (2.5, 5.0, 10.0, 20.0)
    assert tuple(apixaban.covariates) == ("BW", "KI__f_renal_function", "f_cirrhosis")
    # the 24 parameters of the fit (14 PK, 10 PD) have no distribution, so they are always fitted
    assert len(apixaban.parameters) == 24 and all(
        p.distribution is None for p in apixaban.parameters.values()
    )
    assert [p.stage for p in apixaban.fit_parameters.values()].count("PK") == 14
    assert with_vary_parameters(apixaban, True).fit_parameters == apixaban.fit_parameters
    assert apixaban.input_names == ("PODOSE_api", "BW", "KI__f_renal_function", "f_cirrhosis")
    # the full vector: the 51 states and the 5 primary markers; the projection: the 20 clinical observables
    assert len(apixaban.full_names) == 56 and len(apixaban.observables) == 64
    projected = dataclasses.replace(apixaban, observed="projected").measured_names
    assert len(projected) == 20 and "Cve_m7" not in apixaban.observables
    assert {n for n in projected if apixaban.observables[n].role == "derived"} == {
        *("antiXa_activity", "PT", "aPTT", "INR", "mPT", "antiXa_activity_gram", "PT_ratio"),
        *("aPTT_ratio", "INR_relchange", "aPTT_relchange", "mPT_relchange"),
    }
    assert {apixaban.observables[n].fit for n in projected} == {"PK", "PD"}
    assert all(apixaban.observables[n].role == "derived" for n in apixaban.full_names if n in ("PT", "mPT"))


ALPHA, BETA, GAMMA, DELTA = 1.3, 0.9, 0.8, 1.8


def _varying():
    """The case with the four rates as inputs of every trajectory, after the initial values."""
    return with_vary_parameters(read_data_config(DATA / "lotka_volterra.toml"), True)


def test_the_sbml_model_is_the_lotka_volterra_system() -> None:
    config = _varying()
    reference_rates = [ALPHA, BETA, GAMMA, DELTA]
    initial = np.asarray([[1.5, 2.0], [0.9, 1.0], [2.8, 2.4]])
    inputs = np.hstack([initial, np.tile(reference_rates, (3, 1))])
    simulated = simulate_data(mechanistic_model(config), config, inputs)

    def field(_: float, y: np.ndarray) -> list[float]:
        return [ALPHA * y[0] - BETA * y[0] * y[1], GAMMA * y[0] * y[1] - DELTA * y[1]]

    for row, start in enumerate(initial):
        reference = solve_ivp(
            field, (0, config.times[-1]), start, t_eval=config.times, rtol=1e-10, atol=1e-12
        ).y.T
        np.testing.assert_allclose(simulated[row], reference, rtol=1e-5, atol=1e-6)


def test_the_rates_of_a_trajectory_are_its_parameters() -> None:
    """With `vary_parameters` every rate varies between the trajectories: a higher birth rate grows faster."""
    config = _varying()
    slow = [1.0, 1.0, 0.5, BETA, GAMMA, DELTA]
    fast = [1.0, 1.0, 2.5, BETA, GAMMA, DELTA]
    simulated = simulate_data(mechanistic_model(config), config, np.asarray([slow, fast]))
    assert simulated[1, 1, 0] > simulated[0, 1, 0] > 0 and np.isfinite(simulated).all()


def test_the_rates_are_the_same_for_every_trajectory_unless_they_vary() -> None:
    config = read_data_config(DATA / "lotka_volterra.toml")
    assert config.input_names == ("y1", "y2") and tuple(config.fit_parameters) == tuple(config.parameters)
    # the trajectories start from their own initial values and all follow the rates of the model
    inputs = np.asarray([[1.2, 1.7], [2.5, 0.9]])
    simulated = simulate_data(mechanistic_model(config), config, inputs)
    np.testing.assert_allclose(simulated[:, 0, :], inputs, rtol=1e-9)
    assert (simulated[0] != simulated[1]).any()


def test_the_first_inputs_of_a_trajectory_are_its_initial_values() -> None:
    config = _varying()
    assert config.input_names == ("y1", "y2", "alpha", "beta", "gamma", "delta")
    assert tuple(config.initial) == ("y1", "y2") and tuple(config.observables) == ("y1", "y2")
    assert len(config.times) == 81
    inputs = np.asarray([[1.2, 1.7, ALPHA, BETA, GAMMA, DELTA], [2.5, 0.9, 1.0, 0.5, 0.4, 2.0]])
    simulated = simulate_data(mechanistic_model(config), config, inputs)
    np.testing.assert_allclose(simulated[:, 0, :], inputs[:, :2], rtol=1e-9)


def test_apixaban_data_is_pinned() -> None:
    model = read_data_config(DATA / "apixaban.toml").model
    assert model.path is None and model.name == "apixaban"
    assert len(model.ref) == 40 and len(model.sha256) == 64


def test_small_apixaban_synthetic(tmp_path: Path) -> None:
    config = read_data_config(
        write_data(tmp_path, "apixaban.toml", n_subjects=4, times="[0, 60, 240, 1440]", regime='"noise_free"')
    )
    synthetic = generate_data(config)
    assert (
        synthetic.x_names == ("PODOSE_api", "BW", "KI__f_renal_function", "f_cirrhosis")
        and synthetic.n_initial == 1
    )
    # the full vector: the 51 states and the 5 primary markers, observed without noise
    assert len(synthetic.y_names) == 56 and synthetic.y_names == config.full_names
    assert synthetic.y_clean.shape == (4, 4, 56) and np.all(np.isfinite(synthetic.y_clean))
    np.testing.assert_array_equal(synthetic.y, synthetic.y_clean)
    amount, pt = (synthetic.y_clean[..., synthetic.y_names.index(name)] for name in ("Cve_api_amount", "PT"))
    # no drug before the dose; the drug prolongs the prothrombin time
    assert np.all(amount[:, 0] == 0) and np.all(amount[:, 1] > 0)
    assert np.all(pt[:, 1] > pt[:, 0])
    # the dose of every patient is the exact initial value of its dose state
    np.testing.assert_array_equal(synthetic.u0[:, synthetic.u0_names.index("PODOSE_api")], synthetic.x[:, 0])


def test_the_projection_to_the_clinical_observables(tmp_path: Path) -> None:
    config = read_data_config(
        write_data(
            tmp_path, "apixaban.toml", n_subjects=4, times="[0, 60, 240, 1440]", observed='"projected"'
        )
    )
    synthetic = generate_data(config)
    assert len(synthetic.y_names) == 20 and synthetic.y.shape == (4, 4, 20)
    concentration = synthetic.y_clean[..., synthetic.y_names.index("Cve_api")]
    assert np.all(concentration[:, 0] == 0) and np.all(concentration[:, 1] > 0)
    # the full vector is kept as the exact initial values
    assert len(synthetic.u0_names) == 56
