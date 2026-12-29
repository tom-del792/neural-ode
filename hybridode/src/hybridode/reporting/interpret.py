"""A report read by a language model: the report with a comment below every part of it.

The model runs as a command line tool of the user, which the caller names or `HYBRIDODE_LLM_CLI` does,
for example `claude -p` or `gemini -p`: the prompt goes to its standard input. It answers with the
comments alone, each under the heading or the figure it belongs to, and this module puts them into a
copy of the report: a tool which had to repeat the whole report would write tens of thousands of words,
and one answer which breaks off would lose its tables. Without a command, with `command=None`, or with
`HYBRIDODE_NO_LLM=1`, nothing is written and nothing fails: the interpretation is an addition to a
report, never a part of it.
"""

import logging
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

from hybridode.reporting.pdf import write_pdf

logger = logging.getLogger(__name__)

#: stands for the command of the environment, where `None` is the word that none is to be asked
ENVIRONMENT = "<environment>"
#: environment variable which holds the command of the language model
LLM_CLI_ENV = "HYBRIDODE_LLM_CLI"
#: environment variable which leaves every interpretation out if it is set
NO_LLM_ENV = "HYBRIDODE_NO_LLM"
#: the version of the prompt, so that a commented report says which instructions wrote it
PROMPT_VERSION = 3
#: the languages the comments are written in
LANGUAGES = {"en": "English", "de": "German"}
#: seconds the command may take
TIMEOUT = 1800
#: how a command is told which model to use
MODEL_OPTION = "--model"
#: the name of the commented report, beside the `report.md` which stays as it is
COMMENTED = "report_interpreted.md"
#: what begins the line which says where a comment belongs
ANCHOR = "@@ "
#: how many comments an answer has to place for it to count as an interpretation
MINIMUM = 3

PROMPT = """You are reading the evaluation report of a hybrid neural-network ODE model of a PK/PD system.
It belongs to a thesis which asks four questions: what the modelling paradigm buys and what it costs,
that is whether such a model reproduces the mechanistic system, keeps its physical structure, stays
independent of the solver and carries calibrated uncertainty (RQ1); whether it is faster than the
mechanistic simulation at the fidelity it reaches (RQ2); whether it fits an output vector which is only
partially observed (RQ3); and whether it holds beyond the sampling window and beyond the inputs it was
trained on (RQ4).

Your task: write the comments which belong under the parts of this report. Do not repeat the report, do
not rewrite it and do not summarize it as a whole: another program puts your comments into a copy of it.

Answer with nothing but blocks of this shape, one after the other, in the order of the report:

{anchor}<the anchor of the part, copied exactly from the list below>
> the comment, every line beginning with "> ", markdown inside it is allowed

Write the comments in {language}. Use every anchor you have something to say about, and leave out an
anchor rather than filling it with a sentence which says nothing. Invent no anchor which is not listed.

What a comment says, where it applies:
- the title of the report: an executive summary of a few sentences, what the model is, what the data are,
  and the verdict on the four questions;
- a section of the model and of the data: what the structure and the regime mean for what follows, for
  example that an error is measured against data which are the truth;
- a tuning study: what its grid asked, what its figures say about the choice, and whether the chosen
  setting is separated from the others or inside the band of the seeds;
- a table of a layer: which numbers carry the verdict, which are a consequence of another, and which are
  optimistic because the same patients were seen in training;
- a figure: how it is read, what is seen in it, and what it says about the question it belongs to. You
  cannot open the image files, so read the description which the report gives under each figure and the
  numbers of the tables, and say nothing which would need the picture itself;
- the claims at the end: whether the verdicts hold and what weakens them, naming the mechanism, for
  example a double count of the epistemic uncertainty where the data carry no noise, a violation of the
  structure which comes from the free part of the model, or what the model does beyond its window.

Be concrete and quantitative: name the numbers you are reading. Say plainly where the report does not
support a claim. Do not invent a number which is not in the report, and do not repeat a sentence of the
report as a comment of it.

These are the anchors, a heading of the report or the file name of one of its figures:

{anchors}

Here is `report.md`, to read, not to repeat:

{report}
"""


def _command(command: str | None) -> list[str] | None:
    """The command of the language model, split into its parts, or `None` if there is none to run.

    `ENVIRONMENT` in place of a command reads `HYBRIDODE_LLM_CLI`; `None` is the word of the caller that
    no model is to be asked, which the environment does not overrule.
    """
    if command is None:
        logger.info("no command of a language model: no interpretation of the report")
        return None
    if os.environ.get(NO_LLM_ENV):
        logger.info("%s is set: no interpretation of the report", NO_LLM_ENV)
        return None
    text = os.environ.get(LLM_CLI_ENV) if command == ENVIRONMENT else command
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


def anchors(report: str) -> list[str]:
    """What a comment can be put under: every heading of the report and every figure it shows."""
    found = []
    for line in report.splitlines():
        if line.startswith("#"):
            found.append(line.strip())
        elif match := re.match(r"!\[.*]\((.+?)\)", line.strip()):
            found.append(match[1])
    return found


def _place(lines: list[str], anchor: str) -> int | None:
    """The line of the report a comment of `anchor` goes before, or `None` if it has no place there."""
    if anchor.startswith("#"):
        index = next((i for i, line in enumerate(lines) if line.strip() == anchor), None)
        if index is None:
            return None
        # below what the heading itself says, above the heading which follows it
        after = next((i for i in range(index + 1, len(lines)) if lines[i].startswith("#")), len(lines))
        while after > index + 1 and not lines[after - 1].strip():
            after -= 1
        return after
    index = next((i for i, line in enumerate(lines) if f"]({anchor})" in line), None)
    if index is None:
        return None
    # below the description which stands under the figure, which is the next block of text
    after = index + 1
    while after < len(lines) and not lines[after].strip():
        after += 1
    while after < len(lines) and lines[after].strip():
        after += 1
    return after


def _comments(answer: str) -> dict[str, str]:
    """The comments of an answer by the anchor each belongs to, the lines of a comment kept as they are."""
    found: dict[str, str] = {}
    anchor = None
    lines: list[str] = []
    for line in answer.splitlines():
        if line.startswith(ANCHOR):
            if anchor:
                found[anchor] = "\n".join(lines).strip()
            anchor, lines = line[len(ANCHOR) :].strip(), []
        elif anchor:
            lines.append(line)
    if anchor:
        found[anchor] = "\n".join(lines).strip()
    return {key: value for key, value in found.items() if value}


def _merge(report: str, comments: dict[str, str]) -> tuple[str, int]:
    """The report with each comment below its part, and how many of them found their place."""
    lines = report.splitlines()
    placed: dict[int, list[str]] = {}
    for anchor, comment in comments.items():
        index = _place(lines, anchor)
        if index is None:
            logger.warning("no part of the report is called %r: its comment is left out", anchor)
            continue
        placed.setdefault(index, []).append(comment)
    written = []
    for i, line in enumerate(lines):
        for comment in placed.get(i, []):
            written += ["", comment, ""]
        written.append(line)
    for comment in placed.get(len(lines), []):
        written += ["", comment]
    text = "\n".join(written)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n", sum(map(len, placed.values()))


def _build_prompt(directory: Path, language: str = "en") -> str:
    """The prompt which asks for the comments of the report of `directory`, in `language` ('en' or 'de')."""
    if language not in LANGUAGES:
        raise ValueError(f"unknown language {language!r}, one of {sorted(LANGUAGES)}")
    report = (directory / "report.md").read_text(encoding="utf-8")
    return PROMPT.format(
        anchor=ANCHOR,
        language=LANGUAGES[language],
        anchors="\n".join(f"{ANCHOR}{anchor}" for anchor in anchors(report)),
        report=report,
    )


def interpret_report(
    directory: Path, command: str | None = ENVIRONMENT, model: str | None = None, language: str = "en"
) -> Path | None:
    """The report of `directory` with a comment below every part of it, as markdown and as a PDF.

    Args:
        directory: The folder of a report, which holds its `report.md` and its figures.
        command: The command of the language model; left out, the one of `HYBRIDODE_LLM_CLI`, and
            `None` asks none, whatever the environment holds.
        model: Which model the command is to use, added to it as `--model <model>`, which the usual
            tools take (`claude`, `gemini`, `codex`); without it the command chooses.
        language: The language of the comments, 'en' or 'de'.

    Returns:
        The path of the commented markdown, or `None` if no language model was asked: with `command`
        `None`, without a command in the environment either, with `HYBRIDODE_NO_LLM` set, when the
        command failed, or when its answer held fewer than `MINIMUM` comments, which is what a tool
        writes when it declines or breaks off.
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
    if answer.returncode:
        logger.warning("%s failed (exit %d): %s", parts[0], answer.returncode, answer.stderr.strip()[:200])
        return None
    report = (directory / "report.md").read_text(encoding="utf-8")
    text, placed = _merge(report, _comments(answer.stdout))
    if placed < MINIMUM:
        logger.warning(
            "%s answered with %d comments, fewer than the %d which an interpretation needs: %s",
            parts[0],
            placed,
            MINIMUM,
            answer.stdout.strip()[:200],
        )
        return None
    path = directory / COMMENTED
    path.write_text(text, encoding="utf-8")
    logger.info("%d comments in %s", placed, path.name)
    write_pdf(path)
    return path
