"""The page and the PDF of a report."""

from pathlib import Path

import pytest
from matplotlib.figure import Figure

from hybridode.reporting import pdf


def _small_report(folder: Path) -> Path:
    """A report with a table, a figure and a link to another file."""
    folder.mkdir()
    figure = Figure(figsize=(3, 2))
    figure.subplots().plot([0, 1], [0, 1])
    figure.savefig(folder / "splits.png")
    report = folder / "report.md"
    report.write_text(
        "# Report of a < b\n\n| a | b |\n| --- | --- |\n| 1 | 2 |\n\n![Splits](splits.png)\n\n"
        "**Splits.** text [b](../other/report.md#per-seed-values) [c](https://example.org)\n"
    )
    return report


def test_the_page_of_a_report_holds_its_figures_and_no_path(tmp_path: Path) -> None:
    page = pdf.to_html(_small_report(tmp_path / "report"))
    assert "<title>Report of a &lt; b</title>" in page and "<td>1</td>" in page
    assert 'src="data:image/png;base64,' in page and "splits.png" not in page
    # a relative link would become an absolute path of the machine in the PDF
    assert "text b <a" in page and 'href="https://example.org"' in page


def test_a_report_without_a_browser_has_no_pdf(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(pdf.NO_PDF_ENV)
    monkeypatch.setattr(pdf, "find_browser", lambda: None)
    report = _small_report(tmp_path / "report")
    assert pdf.write_pdf(report) is None
    assert "no Chrome, Chromium or Edge" in caplog.text
    assert not report.with_suffix(".pdf").exists()


def test_a_browser_prints_the_pdf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if pdf.find_browser() is None:
        pytest.skip("no browser on this machine")
    report = _small_report(tmp_path / "report")
    assert pdf.write_pdf(report) is None  # `conftest.py` sets the variable which leaves it out
    monkeypatch.delenv(pdf.NO_PDF_ENV)
    path = pdf.write_pdf(report)
    if path is None:
        pytest.skip("the browser of this machine cannot print, such as one in a container")
    assert path == tmp_path / "report" / "report.pdf" and path.read_bytes().startswith(b"%PDF")
