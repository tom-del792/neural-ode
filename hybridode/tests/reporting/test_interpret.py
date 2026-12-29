"""The commented report: a language model is asked only where the user configured one."""

import shutil
import sys
from pathlib import Path

import pytest

from hybridode.reporting.interpret import (
    COMMENTED,
    LLM_CLI_ENV,
    NO_LLM_ENV,
    _build_prompt,
    _command,
    interpret_report,
)

#: a command which answers with its own arguments, to see what the command was called with
ARGUMENTS = "import sys; print('# Report'); print('> ' + ' '.join(sys.argv[1:]))"
#: a command which stands for the language model: it answers with the prompt inside a comment
DUMMY = (
    "import sys; text = sys.stdin.read(); "
    "print('# Report\\n\\n> comment: ' + str(len(text)) + ' characters of prompt')"
)


@pytest.fixture
def report(tmp_path: Path) -> Path:
    (tmp_path / "report.md").write_text("# Report\n\nA table and ![a figure](splits.png).\n")
    (tmp_path / "splits.png").write_bytes(b"")
    return tmp_path


def test_the_prompt_holds_the_report_and_its_figures(report: Path) -> None:
    """The model reads the markdown itself and the names of the figures beside it."""
    prompt = _build_prompt(report)
    assert "A table and ![a figure](splits.png)." in prompt
    assert "- splits.png" in prompt and "English" in prompt
    # the four questions as `reporting.claims` assigns them, not shifted against each other
    assert "calibrated uncertainty (RQ1)" in prompt
    assert "faster than the\nmechanistic simulation at the fidelity it reaches (RQ2)" in prompt
    assert "partially observed (RQ3)" in prompt
    assert "beyond the inputs it was\ntrained on (RQ4)" in prompt
    assert "German" in _build_prompt(report, language="de")
    with pytest.raises(ValueError, match="unknown language"):
        _build_prompt(report, language="fr")


def test_a_configured_command_writes_the_commented_report(
    report: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The answer of the command is the commented report, beside the report, which stays as it is."""
    monkeypatch.delenv(NO_LLM_ENV, raising=False)
    monkeypatch.setenv(LLM_CLI_ENV, f'"{sys.executable}" -c "{DUMMY}"')
    path = interpret_report(report)
    assert path == report / COMMENTED
    assert "> comment:" in path.read_text()
    assert report.joinpath("report.md").read_text().startswith("# Report")


def test_a_command_is_started_by_its_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """A name on the path is resolved, because Windows starts a `.cmd` only by its full path."""
    monkeypatch.delenv(NO_LLM_ENV, raising=False)
    monkeypatch.setenv(LLM_CLI_ENV, f'{Path(sys.executable).name} -c "{DUMMY}"')
    assert _command(None) == [str(Path(shutil.which(Path(sys.executable).name))), "-c", DUMMY]


def test_the_model_is_handed_to_the_command(report: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A chosen model reaches the command as `--model <name>`, and the answer is still the report."""
    monkeypatch.delenv(NO_LLM_ENV, raising=False)
    monkeypatch.setenv(LLM_CLI_ENV, f'"{sys.executable}" -c "{ARGUMENTS}"')
    path = interpret_report(report, model="claude-opus-5-6")
    assert path is not None
    assert "> --model claude-opus-5-6" in path.read_text()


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
    monkeypatch.setenv(LLM_CLI_ENV, f'"{sys.executable}" -c "{DUMMY}"')
    assert interpret_report(report) is None
    assert not (report / COMMENTED).exists()
