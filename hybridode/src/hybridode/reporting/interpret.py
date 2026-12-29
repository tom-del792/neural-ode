"""A report read by a language model: the same report with a comment below every part of it.

The model runs as a command line tool of the user, which is named by `HYBRIDODE_LLM_CLI`, for example
`claude -p` or `gemini -p`: the prompt goes to its standard input, its answer is the commented report.
Without that variable, or with `HYBRIDODE_NO_LLM=1`, nothing is written and nothing fails: the
interpretation is an addition to a report, never a part of it.
"""

import logging
import os
import shlex
import shutil
import subprocess
from pathlib import Path

from hybridode.reporting.pdf import write_pdf

logger = logging.getLogger(__name__)

#: environment variable which holds the command of the language model
LLM_CLI_ENV = "HYBRIDODE_LLM_CLI"
#: environment variable which leaves every interpretation out if it is set
NO_LLM_ENV = "HYBRIDODE_NO_LLM"
#: the version of the prompt, so that a commented report says which instructions wrote it
PROMPT_VERSION = 2
#: the languages the comments are written in
LANGUAGES = {"en": "English", "de": "German"}
#: seconds the command may take
TIMEOUT = 1800
#: how a command is told which model to use
MODEL_OPTION = "--model"
#: the name of the commented report, beside the `report.md` which stays as it is
COMMENTED = "report_interpreted.md"

PROMPT = """You are reading the evaluation report of a hybrid neural-network ODE model of a PK/PD system.
It belongs to a thesis which asks four questions: what the modelling paradigm buys and what it costs,
that is whether such a model reproduces the mechanistic system, keeps its physical structure, stays
independent of the solver and carries calibrated uncertainty (RQ1); whether it is faster than the
mechanistic simulation at the fidelity it reaches (RQ2); whether it fits an output vector which is only
partially observed (RQ3); and whether it holds beyond the sampling window and beyond the inputs it was
trained on (RQ4).

Your task: return the report below unchanged, with a comment inserted below every section, every table
and every figure. A comment is a markdown blockquote, every one of its lines beginning with "> ". Change
nothing else: keep every heading, every table, every link to a figure and their order, and do not drop a
part of the report. Write the comments in {language}.

What a comment says, where it applies:
- the executive summary at the very top, below the title: what the model is, what the data are, and the
  verdict on the four questions in a few sentences;
- a section of the model and of the data: what the structure and the regime mean for what follows, for
  example that an error of a model is measured against data which are the truth;
- a tuning study: what its grid asked, what its figures show about the choice, and whether the chosen
  setting is separated from the others or inside the band of the seeds;
- a table of a layer: which numbers carry the verdict and which are a consequence of another, and which
  of them are optimistic because the same patients were seen in training;
- a figure: how it is read, what is seen in it, and what it says about the question it belongs to;
- the claims at the end: whether the verdicts hold, and what weakens them, naming the mechanism, for
  example a double count of the epistemic uncertainty where the data carry no noise, a violation of the
  structure which comes from the free part of the model, or what the model does beyond its window.

Be concrete and quantitative: name the numbers you are reading. Say plainly where the report does not
support a claim. Do not invent a number which is not in the report, and do not repeat a sentence of the
report as a comment of it.

The files of the report are in `{directory}`. The figures named in it are files beside it:
{figures}

Here is `report.md`:

{report}
"""


def _command(command: str | None) -> list[str] | None:
    """The command of the language model, split into its parts, or `None` if there is none to run."""
    if os.environ.get(NO_LLM_ENV):
        logger.info("%s is set: no interpretation of the report", NO_LLM_ENV)
        return None
    text = command or os.environ.get(LLM_CLI_ENV)
    if not text:
        logger.info("%s is not set: no interpretation of the report", LLM_CLI_ENV)
        return None
    # not posix where a path holds backslashes, and the quotes of such a path are not part of it
    parts = [part.strip('"') for part in shlex.split(text, posix=os.name != "nt")]
    found = shutil.which(parts[0])
    if not found:
        logger.info("%s is not a command which this machine has: no interpretation", parts[0])
        return None
    # the full path, because Windows starts a `.cmd` of a node tool only by its path, not by its name
    return [found, *parts[1:]]


def _build_prompt(directory: Path, language: str = "en") -> str:
    """The prompt which asks for the commented report of `directory`, in `language` ('en' or 'de')."""
    if language not in LANGUAGES:
        raise ValueError(f"unknown language {language!r}, one of {sorted(LANGUAGES)}")
    figures = sorted(path.name for path in directory.glob("*.png"))
    return PROMPT.format(
        language=LANGUAGES[language],
        directory=directory,
        figures="\n".join(f"- {name}" for name in figures) or "- none",
        report=(directory / "report.md").read_text(encoding="utf-8"),
    )


def interpret_report(
    directory: Path, command: str | None = None, model: str | None = None, language: str = "en"
) -> Path | None:
    """The report of `directory` with a comment below every part of it, as markdown and as a PDF.

    Args:
        directory: The folder of a report, which holds its `report.md` and its figures.
        command: The command of the language model; by default the one of `HYBRIDODE_LLM_CLI`.
        model: Which model the command is to use, added to it as `--model <model>`, which the usual
            tools take (`claude`, `gemini`, `codex`); without it the command chooses.
        language: The language of the comments, 'en' or 'de'.

    Returns:
        The path of the commented markdown, or `None` if no language model was asked: without a
        command, with `HYBRIDODE_NO_LLM` set, or when the command failed.
    """
    parts = _command(command)
    if parts is None:
        return None
    if model:
        parts = [*parts, MODEL_OPTION, model]
    prompt = _build_prompt(directory, language)
    logger.info("interpreting %s with %s", directory.name, parts[0])
    answer = subprocess.run(  # noqa: S603 - the command is the one the user configured
        parts, input=prompt, capture_output=True, text=True, timeout=TIMEOUT, encoding="utf-8"
    )
    if answer.returncode or not answer.stdout.strip():
        logger.warning("%s wrote no interpretation (exit %d)", parts[0], answer.returncode)
        return None
    path = directory / COMMENTED
    path.write_text(answer.stdout.strip() + "\n", encoding="utf-8")
    write_pdf(path)
    return path
