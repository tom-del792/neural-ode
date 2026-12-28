"""The PK/PD measures and the checks of the structure of a prediction, against values by hand."""

import numpy as np

from hybridode.data.dataset import SyntheticData
from hybridode.evaluation.pkpd_metrics import auc, negative_share, pkpd_metrics, structure_checks


def test_auc_cmax_tmax() -> None:
    times = np.array([0.0, 1.0, 3.0, 4.0])
    np.testing.assert_allclose(auc(times, np.array([0.0, 2.0, 2.0, 0.0])), 1.0 + 4.0 + 1.0)
    np.testing.assert_allclose(auc(times, np.ones((2, 4))), [4.0, 4.0])


def test_pkpd_metrics(small_synthetic: SyntheticData) -> None:
    valid = small_synthetic.subset("valid")
    perfect = pkpd_metrics(valid.y_clean, valid)
    for errors in perfect.values():
        assert errors == {"auc_rel_error": 0.0, "cmax_rel_error": 0.0, "tmax_error": 0.0}
    # a prediction which is 10 percent too high everywhere
    high = pkpd_metrics(1.1 * valid.y_clean, valid)
    for errors in high.values():
        np.testing.assert_allclose([errors["auc_rel_error"], errors["cmax_rel_error"]], 0.1, rtol=1e-9)
        assert errors["tmax_error"] == 0.0
    # a curve which peaks at another time: tmax is a difference in time, not a ratio
    flat = np.zeros_like(valid.y_clean)
    flat[..., 0] = 1.0
    assert pkpd_metrics(flat, valid)["C"]["tmax_error"] > 0
    assert np.all([0 <= v <= 1 for v in negative_share(valid.y_clean, valid).values()])
    assert negative_share(-np.ones_like(valid.y_clean), valid) == dict.fromkeys(valid.y_names, 1.0)


def test_structure_checks() -> None:
    """Counts of what nothing forbids a surrogate: a substance at the dose, a falling cumulative amount."""
    times = np.array([0.0, 1.0, 2.0, 3.0])
    # drug: zero at the dose; amount: accumulates; baseline: not zero at the dose
    truth = np.stack(
        [np.array([0.0, 1.0, 2.0, 1.0]), np.array([0.0, 1.0, 2.0, 3.0]), np.full(4, 5.0)], axis=-1
    )
    synthetic = SyntheticData(
        times=times,
        x=np.zeros((2, 1)),
        y=np.repeat(truth[None], 2, axis=0),
        y_clean=np.repeat(truth[None], 2, axis=0),
        mask=np.ones((2, 4, 3), dtype=bool),
        split=np.array(["test", "test"]),
        x_names=("dose",),
        y_names=("drug", "amount", "baseline"),
        log_x=(False,),
        n_initial=0,
        u0=np.zeros((2, 0)),
        u0_names=(),
    )
    floors = np.array([0.1, 0.1, 0.1])
    perfect = structure_checks(synthetic.y_clean, synthetic, floors, ("amount",))
    assert perfect["drug"]["before_dose_share"] == 0.0 and np.isnan(perfect["drug"]["decrease_share"])
    assert perfect["amount"]["decrease_share"] == 0.0
    # the baseline is not zero at the dose, so the check does not apply to it
    assert np.isnan(perfect["baseline"]["before_dose_share"])
    prediction = synthetic.y_clean.copy()
    prediction[0, 0, 0] = 0.5  # the drug is there at the time of the dose, in one of two patients
    prediction[1, 2, 1] = 0.5  # the amount falls by 0.5 after 1.0, in the other patient
    prediction[1, 3, 0] = 0.0  # a decrease of the drug is not checked: it is not cumulative
    checks = structure_checks(prediction, synthetic, floors, ("amount",))
    assert checks["drug"]["before_dose_share"] == 0.5 and np.isnan(checks["drug"]["decrease_share"])
    assert checks["amount"]["decrease_share"] == 0.5
    # a fall below the floor is noise
    prediction = synthetic.y_clean.copy()
    prediction[:, 2, 1] -= 0.05
    assert structure_checks(prediction, synthetic, floors, ("amount",))["amount"]["decrease_share"] == 0.0
