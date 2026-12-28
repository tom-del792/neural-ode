"""Publish the results of finished reports on the documentation, without training anything.

A report is a folder in `hybridode/.reports/`: a Single-Variant Report (`<time>--<variant>--<data>`
with `report.json`) or a Cross-Variant Comparison Report (`<time>--comparison--<data>` with
`comparison.md`). Each one named on the command line becomes a snippet `docs/results/<slot>.md`
and, for a single variant, its key figures in `docs/content/images/results/<slot>/`; both are
committed. The slot is `<data>--<regime>--<variant or comparison>`.

A page of `docs/content/models/` includes one file with pymdownx.snippets:
`docs/results/comparisons.md` or `docs/results/<variant>.md`. These are written anew after every
report, with a tab for each system and data regime which has a published result, and hold a short
note as long as there is none. Without a report on the command line only they are written.

    uv run python publish_results.py ../hybridode/.reports/<report> ...

A run with a reduced budget is no result. A report whose status says `demonstration` or
`less_tuned` is refused, and a comparison if one of the reports it is made of does. With
`--allow-demonstration` it is written as a technical example: with a warning, and to a slot
`demonstration--...` of its own, which no page takes up, so it never stands among the results.
"""

import argparse
import json
import math
import re
import shutil
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent
#: the limit of check-added-large-files in .pre-commit-config.yaml
MAX_KB = 2000

#: the variants whose page shows results, published or not
VARIANTS = ("a_mechanistic", "b_simple_nn", "c_spline", "d_neural_ode", "e_latent_ode")
#: titles of the tabs in their order; a system or regime which is not named here comes last
SYSTEMS = {
    "lotka_volterra": "Lotka-Volterra",
    "absorption": "Absorption",
    "apixaban": "Apixaban",
}
REGIMES = {
    "noise_free": "Noise-free",
    "noisy": "Noisy",
    "noisy-projected": "Noisy, partially observed",
    "studies": "Clinical studies",
}

#: the key figures of a Single-Variant Report; one which a variant does not have is left out
FIGURES = {
    "goodness-of-fit.png": "Goodness of fit on the test patients",
    "curves.png": "Predicted and measured time courses",
    "splits.png": "Error on the training, validation and test patients",
    "speed-accuracy.png": "Speed and accuracy",
    "interval-calibration-ensemble.png": "Calibration of the predictive intervals",
}

#: column and key per observable, by evaluation family
OBSERVABLES = (
    ("GMFE (1)", "fold.gmfe"),
    ("within 2-fold (1)", "fold.within_2"),
    ("NRMSE, observations (2)", "nrmse_data"),
    ("NRMSE, truth (2)", "nrmse_truth"),
    ("R², truth (2)", "r2_truth"),
    ("NRMSE, extrapolation (2)", "nrmse_extrap"),
)
#: family, quantity and key of the numbers of the whole run
RUN = (
    ("1", "AIC on the training data", "information.aic"),
    ("1", "BIC on the training data", "information.bic"),
    ("3", "share of test patients with a violation", "surrogate.violations.share"),
    ("3", "numerical error of the solver", "solver.numerical_error.e_num"),
    ("3", "solver evaluations, forward", "solver.evaluations.forward.mean"),
    ("3", "prediction per patient [s]", "runtime.predict_seconds_per_patient"),
    ("3", "speed-up against A", "surrogate.speed.speedup"),
)
UNCERTAINTY = (
    ("NLL", "nll"),
    ("CRPS", "crps"),
    ("coverage at 80 %", "coverage.0.8"),
    ("width at 80 %", "width.0.8"),
    ("coverage at 95 %", "coverage.0.95"),
    ("width at 95 %", "width.0.95"),
)


class Refused(ValueError):
    """The report may not be published."""


def read_report(folder: Path) -> dict:
    """The document of a Single-Variant Report."""
    path = folder / "report.json"
    if not path.is_file():
        raise Refused(f"{folder.name}: there is no report.json")
    document = json.loads(path.read_text(encoding="utf-8"))
    status = document.get("status", {})
    if not {"demonstration", "less_tuned"} <= status.keys():
        raise Refused(f"{folder.name}: the status does not say what kind of run it is")
    return document


def warnings(document: dict) -> list[str]:
    """Why the numbers of a report are no result; empty for a run of the protocol."""
    status, found = document["status"], []
    if status["demonstration"]:
        reasons = "; ".join(status.get("reasons", [])) or "no reason given"
        found.append(f"{document['variant']} is a demonstration: {reasons}")
    if status["less_tuned"]:
        found.append(f"{document['variant']} is less tuned: no study chose its setting")
    return found


def number(value: float | None) -> str:
    """A number with four digits, a dash where it is missing or NaN."""
    return "-" if value is None or math.isnan(value) else f"{value:.4g}"


def spread(entry: dict | None) -> str:
    """Mean ± standard deviation over the runs, the mean alone for one run."""
    if entry is None:
        return "-"
    mean, std = number(entry["mean"]), number(entry["std"])
    return mean if "-" in (mean, std) else f"{mean} ± {std}"


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    """A markdown table with a blank line after it."""
    cells = [[str(cell).replace("|", "\\|") for cell in row] for row in rows]
    rule = "|" + " --- |" * len(header)
    return [f"| {' | '.join(row)} |" for row in [header]] + [
        rule,
        *(f"| {' | '.join(row)} |" for row in cells),
        "",
    ]


def folded(title: str, lines: list[str]) -> list[str]:
    """Lines in a block which the reader opens."""
    inner = [f"    {line}" if line else "" for line in lines]
    return [f'??? note "{title}"', "", *inner]


def banner(found: list[str]) -> list[str]:
    """The warning above numbers which are no result."""
    if not found:
        return []
    return [
        '!!! danger "DEMONSTRATION - not a scientific result"',
        "",
        (
            "    These numbers come from a run with a reduced budget. They show the format of"
            " a report, and may be neither cited nor compared."
        ),
        "",
        *(f"    - {reason}" for reason in found),
        "",
    ]


def provenance(documents: list[dict]) -> list[str]:
    """Where the numbers come from, one row per report."""
    rows = []
    for d in documents:
        spent = d["tuning_spent"]
        changed = " (with uncommitted changes)" if d["uncommitted_changes"] else ""
        observed = f"`{d['regime']}`, observed `{d['observed']}`"
        rows.append(
            [
                f"`{d['variant']}`",
                f"`{d['commit']}`{changed}",
                f"`{d['dataset_hash']}`",
                observed,
                ", ".join(str(seed) for seed in d["summary"]["seeds"]) or "none",
                (
                    f"{spent['studies']} studies, {spent['trials']} trials, "
                    f"{spent['seconds'] / 60:.1f} min"
                ),
                f"{d['created'][:10]}, `{d['device']}`",
            ]
        )
    header = "variant,commit,dataset,data regime,seeds,tuning budget spent,created"
    return ["**Provenance**", "", *table(header.split(","), rows)]


def single(document: dict, figures: list[str], slot: str) -> list[str]:
    """The snippet of a Single-Variant Report."""
    summary = document["summary"]
    observables, run = summary["observables"], summary["evaluation"]
    lines = [
        (
            f"`{document['variant']}` on `{document['data']}`: {summary['runs']} final runs,"
            f" {summary['n_subjects']} test patients. A cell is the mean ± standard deviation"
            " over the seeds; the number in brackets is the evaluation family (1 classical"
            " pharmacometrics, 2 machine learning, 3 model and system diagnostics)."
        ),
        "",
        "**Accuracy per observable**",
        "",
    ]
    lines += table(
        ["observable", *(title for title, _ in OBSERVABLES)],
        [
            [f"`{name}`", *(spread(entry.get(key)) for _, key in OBSERVABLES)]
            for name, entry in observables.items()
        ],
    )
    rows = [
        [family, title, spread(run[key])] for family, title, key in RUN if key in run
    ]
    if rows:
        lines += ["**Whole run**", "", *table(["family", "quantity", "value"], rows)]
    sources = [
        key.removeprefix("uncertainty.").removesuffix(".pooled.nll")
        for key in run
        if key.startswith("uncertainty.") and key.endswith(".pooled.nll")
    ]
    if sources:
        rows = [
            [
                source,
                *(
                    spread(run.get(f"uncertainty.{source}.pooled.{key}"))
                    for _, key in UNCERTAINTY
                ),
            ]
            for source in sources
        ]
        header = ["source", *(title for title, _ in UNCERTAINTY)]
        lines += ["**Uncertainty, all observables pooled**", "", *table(header, rows)]
    if document["claims"]:
        keys = ("claim", "questions", "verdict", "evidence")
        rows = [[claim[key] for key in keys] for claim in document["claims"]]
        lines += ["**Claims**", "", *table(list(keys), rows)]
    lines += seed_values([document])
    for name in figures:
        # relative to a page of content/models/
        lines += [f"![{FIGURES[name]}](../images/results/{slot}/{name})", ""]
        lines += [f"*{FIGURES[name]}.*", ""]
    return lines


def seed_values(documents: list[dict]) -> list[str]:
    """The error of every run, not only of the best one."""
    rows = [
        [
            f"`{d['variant']}`",
            f"`{name}`",
            ", ".join(number(v) for v in entry["values"]),
        ]
        for d in documents
        for name, observable in d["summary"]["observables"].items()
        if (entry := observable.get("nrmse_truth") or observable.get("nrmse_data"))
    ]
    header = ["variant", "observable", "NRMSE of each run, in the order of the seeds"]
    return folded("Values of each run", table(header, rows))


def comparison_sources(folder: Path, text: str) -> list[dict]:
    """The reports which a comparison is made of, from the folders next to it."""
    line = re.search(r"^- created .*from the reports of (.+)$", text, re.MULTILINE)
    names = re.findall(r"`([^`]+)`", line.group(1)) if line else []
    if not names:
        raise Refused(f"{folder.name}: comparison.md does not name its reports")
    return [read_report(folder.parent / name) for name in names]


def comparison(text: str, documents: list[dict]) -> list[str]:
    """The snippet of a Cross-Variant Comparison Report: its notes and tables."""
    head, *sections = re.split(r"^## ", text, flags=re.MULTILINE)
    notes = [line for line in head.splitlines() if line.startswith("- ")]
    lines = [*notes[1:], ""]  # the first one names the folders, see the provenance
    for section in sections:
        if "No hybrid variant is implemented yet" in section:
            continue
        lines += [f"**{section.splitlines()[0]}**", *section.splitlines()[1:], ""]
    text = "\n".join(lines).replace(" +- ", " ± ").replace("a +- b", "a ± b")
    # bold instead of headings, so several comparisons fit on one page
    text = re.sub(r"^###+ (.+)$", r"**\1**", text, flags=re.MULTILINE)
    # the linked reports are not on the site; the values of each run are in a table below
    text = text.replace("behind the link in the last column", "in the table below")
    text = re.sub(
        r" \[[^\]]*\]\([^)]*report\.md[^)]*\) \|$", "", text, flags=re.MULTILINE
    )
    text = re.sub(
        r"^(\|.*) per-seed values \|\n(\|.*) --- \|$",
        r"\1\n\2",
        text,
        flags=re.MULTILINE,
    )
    return [*text.splitlines(), "", *seed_values(documents)]


def ordered(names: set[str], titles: dict[str, str]) -> list[str]:
    """Names in the order of their titles, the ones without a title last."""
    known = list(titles)
    return sorted(
        names, key=lambda n: (known.index(n) if n in titles else len(known), n)
    )


def write_pages(docs: Path) -> list[Path]:
    """Write the files which the pages include, from the snippets in `docs/results/`.

    One file per variant and one for the comparisons, with tabs only for the systems and regimes
    which have a snippet. The snippets of demonstrations are left out.
    """
    results = docs / "results"
    results.mkdir(exist_ok=True)
    found: dict[str, dict[str, set[str]]] = {
        name: {} for name in (*VARIANTS, "comparison")
    }
    for path in results.glob("*--*--*.md"):
        if path.name.startswith("demonstration--"):
            continue
        data, regime, kind = path.stem.rsplit("--", 2)
        found.setdefault(kind, {}).setdefault(data, set()).add(regime)
    pages = []
    for kind, systems in found.items():
        lines = ["<!-- written by docs/publish_results.py, do not edit -->", ""]
        for data in ordered(set(systems), SYSTEMS):
            lines += [f'=== "{SYSTEMS.get(data, data)}"', ""]
            for regime in ordered(systems[data], REGIMES):
                lines += [f'    === "{REGIMES.get(regime, regime)}"', ""]
                lines += [
                    f'        --8<-- "docs/results/{data}--{regime}--{kind}.md"',
                    "",
                ]
        if not systems:
            subject = "comparison" if kind == "comparison" else f"run of `{kind}`"
            lines += [
                '!!! note "No published result yet"',
                "",
                (
                    f"    No {subject} of the full evaluation protocol is published"
                    " yet. The walk-throughs show how it is run."
                ),
                "",
            ]
        page = results / ("comparisons.md" if kind == "comparison" else f"{kind}.md")
        page.write_text(
            "\n".join(lines).rstrip() + "\n", encoding="utf-8", newline="\n"
        )
        pages.append(page)
    return pages


def publish(
    folder: Path, docs: Path, allow: bool = False, figures: list[str] | None = None
) -> Path:
    """Write the snippet and the figures of one report and return the path of the snippet.

    The files which the pages include are written anew. Nothing is written if the report is refused.
    """
    if (folder / "comparison.md").is_file():
        text = (folder / "comparison.md").read_text(encoding="utf-8")
        documents = comparison_sources(folder, text)
        if all(d["variant"] == "a_mechanistic" for d in documents):
            raise Refused(f"{folder.name}: no trained variant is left to compare")
        kind, chosen = "comparison", []
    else:
        documents = [read_report(folder)]
        kind = documents[0]["variant"]
        chosen = [n for n in figures or FIGURES if (folder / n).is_file()]
    found = [reason for d in documents for reason in warnings(d)]
    if found and not allow:
        raise Refused(f"{folder.name}: {'; '.join(found)}")
    for name in chosen:
        if (folder / name).stat().st_size > MAX_KB * 1024:
            raise Refused(f"{folder.name}: {name} is larger than {MAX_KB} KB")

    first = documents[0]
    regime = first["regime"] + ("" if first["observed"] == "full" else "-projected")
    slot = f"{first['data']}--{regime}--{kind}"
    if found:
        slot = f"demonstration--{slot}"
    images = docs / "content" / "images" / "results" / slot
    if images.exists():
        shutil.rmtree(images)
    if chosen:
        images.mkdir(parents=True)
        for name in chosen:
            shutil.copyfile(folder / name, images / name)
    if kind == "comparison":
        body = comparison(text, documents)
    else:
        body = single(first, chosen, slot)
    lines = [
        f"<!-- written by docs/publish_results.py from {folder.name}, do not edit -->",
        "",
        *banner(found),
        *body,
        *provenance(documents),
    ]
    snippet = docs / "results" / f"{slot}.md"
    snippet.parent.mkdir(exist_ok=True)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).rstrip() + "\n"
    snippet.write_text(text, encoding="utf-8", newline="\n")
    write_pages(docs)
    return snippet


def main(argv: list[str] | None = None) -> int:
    """Publish the named reports; exit code 1 if one is refused."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "reports", nargs="*", type=Path, help="folders of finished reports"
    )
    parser.add_argument(
        "--allow-demonstration",
        action="store_true",
        help="write a reduced or untuned run as a technical example with a warning",
    )
    parser.add_argument(
        "--figures", nargs="+", choices=FIGURES, help="only these figures, default all"
    )
    args = parser.parse_args(argv)
    refused = 0
    for folder in args.reports:
        try:
            path = publish(
                folder.resolve(), DOCS, args.allow_demonstration, args.figures
            )
        except Refused as error:
            print(f"refused: {error}", file=sys.stderr)
            refused = 1
        else:
            print(f"written: docs/results/{path.name}")
    if not args.reports:
        write_pages(DOCS)
    return refused


if __name__ == "__main__":
    sys.exit(main())
