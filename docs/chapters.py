"""Write the methodology chapters of the thesis as pages of the documentation.

The chapters are not part of the repository. Where their folder exists, they are copied into
`content/methodology/`; everywhere else (CI, a fresh clone) a placeholder is written for each of
them, so that the navigation and the links are the same in both cases. The pages are generated,
not committed (see .gitignore). Run from anywhere:

    python docs/chapters.py                   the chapters, or placeholders without them
    python docs/chapters.py --placeholders    the placeholders in any case

The chapters are only read. Markdown nests the content of a list by the width of its marker,
Python-Markdown (which builds the site) by four spaces, so the copy is indented again.
"""

import argparse
import re
import shutil
from pathlib import Path

DOCS = Path(__file__).resolve().parent
SOURCE = DOCS.parent / "local" / "thesis-docs"
TARGET = DOCS / "content" / "methodology"

#: file name and title; the file names stay, so the links between the chapters work
CHAPTERS = {
    "01-introduction.md": "Introduction",
    "02-model_setup.md": "Model Setup",
    "03-model_data.md": "Model Data",
    "04-model-tuning.md": "Model Tuning",
    "05-evaluation.md": "Model Evaluation",
    "06-report.md": "Model Report",
    "07-test-concept.md": "Software Verification and Test Concept",
    "08-sbml2jax.md": "SBML-to-JAX Conversion",
    "appendix_apixaban.md": "Appendix A: Equations of the Apixaban Model",
}
FIGURES = ("figures/tuning-diagnostics-schematic.png",)

PLACEHOLDER = """# {title}

!!! note "Not part of the public documentation yet"

    This chapter of the thesis is still being written. The software is described in
    [Models](../models/index.md) and [sbml2jax](../sbml2jax/index.md).
"""

ITEM = re.compile(r"(?:[*+-]|\d+\.) +")


def indent_lists(text: str) -> str:
    """Indent the content of lists by four spaces per level and separate an item from text above it."""
    lines: list[str] = []
    levels: list[int] = []  # per open list item: the column where its content starts
    fenced = html = False
    for line in text.splitlines():
        body = line.lstrip(" ")
        if body.startswith("```"):
            fenced = not fenced
        if body.startswith("<div"):
            html = True
        if fenced or html or not body or body.startswith("```"):
            lines.append(line)
            html = html and "</div>" not in line
            continue
        column = len(line) - len(body)
        while levels and column < levels[-1]:
            levels.pop()
        item = ITEM.match(body)
        above = lines[-1] if lines else ""
        if item and above.strip() and not ITEM.match(above.lstrip(" ")):
            lines.append("")
        extra = column - (levels[-1] if levels else 0)
        lines.append(" " * (4 * len(levels) + extra) + body)
        if item:
            levels.append(column + item.end())
    return "\n".join(lines) + "\n"


def write_pages(source: Path | None, target: Path) -> None:
    """Replace `target` by the chapters of `source`, or by placeholders if it is `None`."""
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for name, title in CHAPTERS.items():
        if source is None:
            page = PLACEHOLDER.format(title=title)
        else:
            page = indent_lists((source / name).read_text(encoding="utf-8"))
        (target / name).write_text(page, encoding="utf-8", newline="\n")
    if source is not None:
        for name in FIGURES:
            (target / name).parent.mkdir(exist_ok=True)
            shutil.copyfile(source / name, target / name)


def main() -> None:
    """Write the pages and say which of the two it was."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--placeholders", action="store_true", help="ignore the chapters"
    )
    placeholders = parser.parse_args().placeholders or not SOURCE.is_dir()
    write_pages(None if placeholders else SOURCE, TARGET)
    kind = "placeholders" if placeholders else "chapters"
    print(f"{len(CHAPTERS)} {kind} written to {TARGET.relative_to(DOCS).as_posix()}/")


if __name__ == "__main__":
    main()
