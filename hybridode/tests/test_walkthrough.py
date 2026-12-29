"""The notebooks of `notebooks/`: checked without running them, and run on request.

Every test run checks what a change of the package or of a notebook breaks: the outputs are cleared, the
parameters and the headings are the agreed ones, the code parses and every name it takes from the package
exists. The notebooks themselves train models for minutes and run only with `HYBRIDODE_WALKTHROUGHS=1`:
then the data and a tiny budget of the tuning replace their assignments in the cell tagged `parameters`,
every other parameter keeps the value of the notebook, and the generated files go to the temporary
`HYBRIDODE_RUNS` of the test.
"""

import ast
import importlib
import json
import os
import re
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

from hybridode.data.studies import read_studies_config

from .conftest import CONFIGS

PACKAGE = "hybridode"
NOTEBOOKS = Path(__file__).parents[1] / "notebooks"
#: the study data of one of the notebooks; a local copy, not part of the repository
STUDIES = CONFIGS / "apixaban.toml"

#: the second-level headings of the walk-throughs of the networks: the six steps and the summary
STEPS = (
    "Configuration",
    "Model setup",
    "Model data",
    "Model tuning: training, validation, and selection",
    "Model evaluation",
    "Report",
    "Summary",
)
BUDGET = (
    "DATA",
    "REGIME",
    "VARY_PARAMETERS",
    "TRIALS",
    "TIME_LIMIT",
    "SEEDS",
    "STEPS",
    "N_PATIENTS",
    "LLM_CLI",
    "LLM_MODEL",
)
#: the parameters and the headings of every notebook; a new notebook is added here
CONTRACTS = {
    "walkthrough_a_mechanistic": (
        ("VARIANT", "DATA", "REGIME", "VARY_PARAMETERS", "SCAN_POINTS", "SCAN_FACTOR", "N_PATIENTS"),
        (
            "1 Configuration",
            "2 Model setup",
            "3 Model data",
            "4 Numerical simulation",
            "5 Dynamics",
            "Summary",
        ),
    ),
    "walkthrough_a_studydataexploration": (
        ("CASE",),
        (
            "1. The configuration and the two sources",
            "2. One measurement",
            "3. Coverage: who measured what",
            "4. The conditions, next to the synthetic data",
            "5. The time courses",
            "6. Data quality",
            "7. Measurements against the predictions of the authors",
            "8. Reproducing one prediction ourselves",
            "Summary",
        ),
    ),
    "walkthrough_b_simple_nn": (("VARIANT", *BUDGET, "FROM_REPORT"), STEPS),
    "walkthrough_c_spline": (("VARIANT", *BUDGET, "FROM_REPORT"), STEPS),
    "walkthrough_d_neural_ode": (("VARIANT", *BUDGET, "FROM_REPORT"), STEPS),
    "walkthrough_e_latent_ode": (("VARIANT", *BUDGET, "FROM_REPORT"), STEPS),
    "walkthrough_model_comparison": (BUDGET, STEPS),
}

#: the budget of each round of the tuning: trials, seconds per trial, seeds and (Adam, L-BFGS) steps, on a
#: tiny scale; and no language model, so that a test run never calls the tool of the user
TUNING = {
    "TRIALS": "2",
    "TIME_LIMIT": "900",
    "SEEDS": "2",
    "STEPS": "(60, 5)",
    "LLM_CLI": "None",
}
#: seconds a cell may take. Generous, because the notebooks run in parallel with each other, and a cell
#: which takes seconds alone can take minutes under that load.
CELL_TIMEOUT = 5400

run_on_request = pytest.mark.skipif(
    not os.environ.get("HYBRIDODE_WALKTHROUGHS"), reason="set HYBRIDODE_WALKTHROUGHS=1"
)


def check(document: dict, parameters: tuple[str, ...], headings: tuple[str, ...]) -> list[str]:
    """What is wrong with a notebook, found without running it.

    Outputs which were not cleared, other headings than `headings`, other parameters than `parameters` in
    its one cell tagged `parameters`, code which does not parse, and names of the package which do not
    exist: imported ones and attributes of an imported one.
    """
    problems, tagged, names = [], [], {}
    for number, cell in enumerate(document["cells"]):
        if cell.get("outputs") or cell.get("execution_count") is not None:
            problems.append(f"cell {number} has outputs")
        if cell["cell_type"] != "code":
            continue
        try:
            tree = ast.parse("".join(cell["source"]))
        except SyntaxError as error:
            problems.append(f"cell {number}: {error}")
            continue
        if "parameters" in cell["metadata"].get("tags", []):
            assigned = [node for node in tree.body if isinstance(node, ast.Assign)]
            tagged.append(tuple(target.id for node in assigned for target in node.targets))
        for node in ast.walk(tree):
            try:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split(".")[0] == PACKAGE:
                            importlib.import_module(alias.name)
                elif isinstance(node, ast.ImportFrom) and node.module.split(".")[0] == PACKAGE:
                    module = importlib.import_module(node.module)
                    for alias in node.names:
                        if not hasattr(module, alias.name):
                            importlib.import_module(f"{node.module}.{alias.name}")
                        names[alias.asname or alias.name] = getattr(module, alias.name)
            except ImportError as error:
                problems.append(f"cell {number}: {error}")
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                owner = names.get(node.value.id)
                if owner is not None and not hasattr(owner, node.attr):
                    problems.append(f"cell {number}: {node.value.id}.{node.attr} does not exist")
    if tagged != [parameters]:
        problems.append(f"parameters {tagged} instead of {parameters}")
    text = "\n".join("".join(c["source"]) for c in document["cells"] if c["cell_type"] == "markdown")
    found = tuple(re.findall(r"^## (.+)$", text, flags=re.M))
    if found != headings:
        problems.append(f"headings {found} instead of {headings}")
    return problems


def test_every_notebook_has_a_contract() -> None:
    assert {path.stem for path in NOTEBOOKS.glob("*.ipynb")} == set(CONTRACTS)


@pytest.mark.parametrize("name", CONTRACTS)
def test_notebook_is_sound(name: str) -> None:
    document = json.loads((NOTEBOOKS / f"{name}.ipynb").read_text(encoding="utf-8"))
    assert check(document, *CONTRACTS[name]) == []


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("from hybridode.nowhere import x", "nowhere"),
        ("from hybridode import not_there", "not_there"),
        ("import hybridode.nowhere", "nowhere"),
        ("from hybridode import cli\ncli.not_there()", "cli.not_there does not exist"),
        ("x = (1", "was never closed"),
    ],
)
def test_the_check_finds_broken_code(source: str, message: str) -> None:
    cell = {"cell_type": "code", "metadata": {}, "source": source, "outputs": [], "execution_count": None}
    settings = cell | {"metadata": {"tags": ["parameters"]}, "source": "DATA = 1"}
    assert (
        check({"cells": [settings, cell | {"source": "from hybridode.cli import main"}]}, ("DATA",), ()) == []
    )
    (problem,) = check({"cells": [settings, cell]}, ("DATA",), ())
    assert message in problem


def test_the_check_finds_outputs_and_other_parameters_and_headings() -> None:
    cell = {"cell_type": "code", "metadata": {"tags": ["parameters"]}, "source": "DATA = 1"}
    ran = cell | {"outputs": [{}], "execution_count": 1}
    problems = check({"cells": [ran]}, ("CASE",), ("Report",))
    assert [problem.split()[0] for problem in problems] == ["cell", "parameters", "headings"]


def _run(notebook: str, **values: object) -> None:
    """Runs a notebook with other values of the parameters in its cell tagged `parameters`.

    A value replaces the assignment of the same name in the cell, the other parameters keep what the
    notebook says, so a new parameter of a notebook needs no change here. A name which the cell does
    not assign is an error.
    """
    document = nbformat.read(NOTEBOOKS / f"{notebook}.ipynb", as_version=4)
    [cell] = [cell for cell in document.cells if "parameters" in cell.metadata.get("tags", [])]
    source = cell.source
    for name, value in values.items():
        source, n = re.subn(
            rf"^{name} = .*$", lambda _, name=name, value=value: f"{name} = {value}", source, flags=re.M
        )
        assert n == 1, f"{notebook} has no parameter {name}"
    cell.source = source
    resources = {"metadata": {"path": str(NOTEBOOKS)}}
    NotebookClient(document, timeout=CELL_TIMEOUT, resources=resources).execute()


@run_on_request
@pytest.mark.parametrize("variant", ["b_simple_nn", "c_spline", "d_neural_ode", "e_latent_ode"])
def test_walkthrough_runs(variant: str) -> None:
    """The networks on the small model: configuration to report on a tiny budget."""
    _run(f"walkthrough_{variant}", DATA="'absorption'", **TUNING)


@run_on_request
def test_study_data_walkthrough_runs() -> None:
    """The study data, which only run where the local copy of the model repository is."""
    root = read_studies_config(STUDIES).root
    if not root.exists():
        pytest.skip(f"no local copy of the model repository at {root}")
    _run("walkthrough_a_studydataexploration", CASE="'apixaban'")


@run_on_request
def test_mechanistic_walkthrough_runs() -> None:
    """Run the reference solve with known parameters."""
    _run("walkthrough_a_mechanistic", DATA="'absorption'", N_PATIENTS="2")


@run_on_request
def test_model_comparison_walkthrough_runs() -> None:
    """A, B, C, D and E on one system with their tuning and evaluation, on a tiny budget, noise-free."""
    _run("walkthrough_model_comparison", DATA="'lotka_volterra'", REGIME="'noise_free'", **TUNING)
