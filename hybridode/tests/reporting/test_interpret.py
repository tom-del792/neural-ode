"""The commented report: a language model is asked only where the user configured one."""

import shutil
import sys
from pathlib import Path

import pytest

from hybridode.reporting.interpret import (
    COMMENTED,
    ENVIRONMENT,
    LLM_CLI_ENV,
    NO_LLM_ENV,
    _build_prompt,
    _command,
    _comments,
    _merge,
    anchors,
    interpret_report,
)

#: a report of the shape which `reporting` writes: headings, a figure with its description and a table
REPORT = """# Report of b on absorption

## 1. Model specification

A sentence about the model.

## 2. Figures

![splits: the error on the parts of the split](splits.png)

**splits.** How to read it, written by the protocol.

| a | b |
| --- | --- |
| 1 | 2 |
"""
#: the answer of a language model: comments alone, each under the anchor it belongs to
ANSWER = """@@ # Report of b on absorption
> The summary of the report.
@@ ## 1. Model specification
> What the structure means.
@@ splits.png
> What the figure shows.
@@ ## 9. A section which does not exist
> Nowhere to put this.
"""
#: a command which answers with a fixed text, whatever it is asked
ECHO = "import sys; sys.stdin.read(); print({text!r})"
#: a command which puts its own arguments into a comment, to see how it was called
ARGUMENTS = (
    "import sys; sys.stdin.read(); "
    "print('@@ # Report of b on absorption'); print('> ' + ' '.join(sys.argv[1:])); "
    "print('@@ ## 1. Model specification'); print('> x'); "
    "print('@@ splits.png'); print('> y')"
)


def _cli(program: str) -> str:
    return f'"{sys.executable}" -c "{program}"'


@pytest.fixture
def report(tmp_path: Path) -> Path:
    (tmp_path / "report.md").write_text(REPORT, encoding="utf-8")
    (tmp_path / "splits.png").write_bytes(b"")
    return tmp_path


def test_the_anchors_are_the_headings_and_the_figures() -> None:
    """A comment can go under a heading of the report or under a figure, named by its file."""
    assert anchors(REPORT) == [
        "# Report of b on absorption",
        "## 1. Model specification",
        "## 2. Figures",
        "splits.png",
    ]


def test_a_comment_goes_below_its_part_and_an_unknown_anchor_is_left_out() -> None:
    """Below the text of a heading, above the heading which follows; below the words under a figure."""
    found = _comments(ANSWER)
    assert list(found) == [
        "# Report of b on absorption",
        "## 1. Model specification",
        "splits.png",
        "## 9. A section which does not exist",
    ]
    text, placed = _merge(REPORT, found)
    assert placed == 3
    lines = text.splitlines()
    description = lines.index("**splits.** How to read it, written by the protocol.")
    assert lines[lines.index("# Report of b on absorption") + 2] == "> The summary of the report."
    # the comment of a section stands below its sentence, not between the heading and the sentence
    assert lines.index("A sentence about the model.") < lines.index("> What the structure means.")
    assert lines.index("> What the structure means.") < lines.index("## 2. Figures")
    # the comment of a figure stands below the description, not between the image and its words
    assert description < lines.index("> What the figure shows.")
    assert "Nowhere to put this." not in text
    # nothing of the report itself is lost or changed
    for line in REPORT.splitlines():
        assert line in lines


def test_the_prompt_holds_the_report_and_its_anchors(report: Path) -> None:
    """The model reads the report and the list of the places a comment may go."""
    prompt = _build_prompt(report)
    assert "A sentence about the model." in prompt
    assert "@@ splits.png" in prompt and "@@ ## 1. Model specification" in prompt
    assert "English" in prompt and "German" in _build_prompt(report, language="de")
    # the four questions as `reporting.claims` assigns them, not shifted against each other
    assert "calibrated uncertainty (RQ1)" in prompt
    assert "faster than the\nmechanistic simulation at the fidelity it reaches (RQ2)" in prompt
    assert "partially observed (RQ3)" in prompt
    assert "beyond the inputs it was\ntrained on (RQ4)" in prompt
    with pytest.raises(ValueError, match="unknown language"):
        _build_prompt(report, language="fr")


def test_a_configured_command_writes_the_commented_report(
    report: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The comments of the answer stand in a copy of the report, which itself stays as it is."""
    monkeypatch.delenv(NO_LLM_ENV, raising=False)
    monkeypatch.setenv(LLM_CLI_ENV, _cli(ECHO.format(text=ANSWER)))
    path = interpret_report(report)
    assert path == report / COMMENTED
    text = path.read_text()
    assert "> The summary of the report." in text and "| 1 | 2 |" in text
    assert report.joinpath("report.md").read_text() == REPORT


def test_an_answer_without_comments_writes_nothing(
    report: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A tool which declines or breaks off answers in prose: that is no interpretation of the report."""
    monkeypatch.delenv(NO_LLM_ENV, raising=False)
    monkeypatch.setenv(LLM_CLI_ENV, _cli(ECHO.format(text="I stopped and will not write this report.")))
    assert interpret_report(report) is None
    assert not (report / COMMENTED).exists()
    assert "fewer than the" in caplog.text


def test_the_model_is_handed_to_the_command(report: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A chosen model reaches the command as `--model <name>`."""
    monkeypatch.delenv(NO_LLM_ENV, raising=False)
    monkeypatch.setenv(LLM_CLI_ENV, _cli(ARGUMENTS))
    path = interpret_report(report, model="claude-opus-5-6")
    assert path is not None
    assert "> --model claude-opus-5-6" in path.read_text()


def test_a_command_is_started_by_its_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """A name on the path is resolved, because Windows starts a `.cmd` only by its full path."""
    monkeypatch.delenv(NO_LLM_ENV, raising=False)
    name = Path(sys.executable).name
    monkeypatch.setenv(LLM_CLI_ENV, f'{name} -c "print()"')
    assert _command(ENVIRONMENT) == [str(Path(shutil.which(name))), "-c", "print()"]


@pytest.mark.parametrize("command", ["", "a-command-which-no-machine-has -p"])
def test_without_a_language_model_nothing_is_written(
    report: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """No command, or one which is not installed: no file, no failure."""
    monkeypatch.delenv(NO_LLM_ENV, raising=False)
    monkeypatch.setenv(LLM_CLI_ENV, command)
    assert interpret_report(report) is None
    assert not (report / COMMENTED).exists()


def test_the_switch_leaves_every_interpretation_out(report: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`HYBRIDODE_NO_LLM` wins over a configured command, as the tests and the walk-throughs run."""
    monkeypatch.setenv(NO_LLM_ENV, "1")
    monkeypatch.setenv(LLM_CLI_ENV, _cli(ECHO.format(text=ANSWER)))
    assert interpret_report(report) is None
    assert not (report / COMMENTED).exists()


def test_no_command_of_the_caller_wins_over_the_environment(
    report: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`command=None` is a decision of the caller, which a configured command does not overrule."""
    monkeypatch.delenv(NO_LLM_ENV, raising=False)
    monkeypatch.setenv(LLM_CLI_ENV, _cli(ECHO.format(text=ANSWER)))
    assert interpret_report(report, command=None) is None
    assert not (report / COMMENTED).exists()
    assert interpret_report(report) is not None  # left out, the command of the environment is asked
