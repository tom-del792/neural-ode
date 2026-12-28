"""The Cross-Variant Comparison of several reports."""

import json
from pathlib import Path

import pytest

from hybridode.data.config import DataConfig
from hybridode.reporting import summary_report
from hybridode.reporting.comparison import write_comparison
from hybridode.reporting.summary_report import write_report
from hybridode.setup.config import LearningConfig
from tests.reporting.conftest import clock, final_runs


@pytest.mark.usefixtures("two_seeds")
def test_comparison_of_the_variants_against_a(
    small_config: DataConfig,
    fitted_a: Path,
    tiny: LearningConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One row per variant, A as the reference, demonstrations left out, the hybrids prepared and empty."""
    folder = tmp_path / "reports"
    monkeypatch.setattr(summary_report, "datetime", clock(1))
    a_report = write_report([fitted_a], directory=folder)
    monkeypatch.setattr(summary_report, "datetime", clock(2))
    b_report = write_report(final_runs(small_config, tiny), directory=folder)
    monkeypatch.setattr(summary_report, "datetime", clock(3))
    c_report = write_report(
        final_runs(small_config, tiny, "c_spline"), directory=folder, demonstration="reduced step budget"
    )

    comparison = write_comparison([c_report, b_report, a_report])
    text = comparison.read_text()
    assert comparison.name == "comparison.md" and comparison.parent.parent == folder
    assert comparison.parent.name.endswith(f"--comparison--{small_config.name}")
    assert "## 1. Purely data-driven surrogates B to E against A" in text
    assert "## 2. Mechanistic-neural hybrids F to I" in text
    # A first, then the surrogates; C is a demonstration and is left out and named
    accuracy = text.split("### Accuracy per observable")[1].split("### Complexity")[0]
    assert accuracy.index("a_mechanistic") < accuracy.index("b_simple_nn") and "c_spline" not in accuracy
    assert "left out as demonstrations**: c_spline (reduced step budget)" in text
    # the values of every seed are one link away, the cost columns are there
    assert f"](../{b_report.parent.name}/report.md#per-seed-values)" in accuracy
    for column in ("speed-up against A", "spent tuning budget", "training or fit (s)", "parameters k"):
        assert column in text
    assert "less tuned" in text and "reference" in text and "fitted, not tuned" in text
    assert "matched by architecture" in text or "no trained variant" in text
    assert "### Verdicts on the claims" in text and "Recovers the mechanistic parameters" in text
    assert "No hybrid variant is implemented yet" in text
    for variant in ("f_algebraic", "g_ude", "h_pinn", "i_coupled"):
        assert f"| {variant} |" in text

    # the same trunk is the precondition, and a demonstration alone is no comparison
    with pytest.raises(ValueError, match="demonstration"):
        write_comparison([c_report])
    with pytest.raises(ValueError, match="no report"):
        write_comparison([])
    other = json.loads(b_report.with_suffix(".json").read_text()) | {
        "variant": "e_latent_ode",
        "split_seed": 99,
    }
    elsewhere = folder / "e.md"
    elsewhere.write_text("")
    elsewhere.with_suffix(".json").write_text(json.dumps(other))
    with pytest.raises(ValueError, match="split_seed"):
        write_comparison([b_report, elsewhere])
    with pytest.raises(ValueError, match="two reports"):
        write_comparison([b_report, b_report])


@pytest.mark.usefixtures("two_seeds")
def test_reports_and_comparison_on_lotka_volterra_with_variant_a(
    lotka_config: DataConfig,
    fitted_lotka_a: Path,
    tiny: LearningConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Single-Variant Reports of A and B and their comparison on the second small case."""
    folder = tmp_path / "reports"
    monkeypatch.setattr(summary_report, "datetime", clock(1))
    a_report = write_report([fitted_lotka_a], directory=folder)
    monkeypatch.setattr(summary_report, "datetime", clock(2))
    b_report = write_report(final_runs(lotka_config, tiny), directory=folder)
    a_text, b_text = a_report.read_text(), b_report.read_text()
    assert (
        "Recovers the mechanistic parameters" in a_text
        and "Recovers the mechanistic parameters" not in b_text
    )
    assert "Source of the uncertainty: **measurement + parameter**" in a_text
    assert "Source of the uncertainty: **measurement + parameter**" in b_text
    comparison = write_comparison([b_report, a_report])
    assert comparison.parent.name.endswith(f"--comparison--{lotka_config.name}")
    accuracy = comparison.read_text().split("### Accuracy per observable")[1].split("### Complexity")[0]
    assert accuracy.index("a_mechanistic") < accuracy.index("b_simple_nn")
