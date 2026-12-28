"""The walk-through notebooks: checked without running them, and run on request.

Every test run checks what a change of the package or of a notebook breaks: the outputs are cleared, the
parameters are the agreed ones, the code parses and every name it takes from the package exists.

With `SBML2JAX_WALKTHROUGHS=1` the notebooks run as well: `walkthrough.ipynb` for the small model and a
case of the SBML test suite, `walkthrough_testsuite.ipynb` for two cases, with its results and report in a
temporary directory. The settings are set by replacing the cell tagged `parameters`. The suite is
downloaded once, as in `test_models.py`.
"""

import ast
import importlib
import json
import os
import shutil
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

PACKAGE = "sbml2jax"
NOTEBOOKS = Path(__file__).parents[1] / "notebooks"
#: the parameters of every notebook; a new notebook is added here
PARAMETERS = {
    "walkthrough": ("MODEL",),
    "walkthrough_testsuite": ("CASES", "PROCESSES", "RESULTS", "REPORT"),
}
#: cases of the SBML test suite which pass: reactions only, and a hierarchical (comp) model
TESTSUITE_CASES = ["00001", "01124"]

run_on_request = pytest.mark.skipif(
    not os.environ.get("SBML2JAX_WALKTHROUGHS"), reason="set SBML2JAX_WALKTHROUGHS=1"
)


def check(document: dict, parameters: tuple[str, ...]) -> list[str]:
    """What is wrong with a notebook, found without running it.

    Outputs which were not cleared, other parameters than `parameters` in its one cell tagged
    `parameters`, code which does not parse, and names of the package which do not exist: imported ones
    and attributes of an imported one.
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
    return problems


def test_every_notebook_has_its_parameters() -> None:
    assert {path.stem for path in NOTEBOOKS.glob("*.ipynb")} == set(PARAMETERS)


@pytest.mark.parametrize("name", PARAMETERS)
def test_notebook_is_sound(name: str) -> None:
    document = json.loads((NOTEBOOKS / f"{name}.ipynb").read_text(encoding="utf-8"))
    assert check(document, PARAMETERS[name]) == []


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("from sbml2jax.nowhere import x", "nowhere"),
        ("from sbml2jax import not_there", "not_there"),
        ("import sbml2jax.nowhere", "nowhere"),
        ("from sbml2jax import cli\ncli.not_there()", "cli.not_there does not exist"),
        ("x = (1", "was never closed"),
    ],
)
def test_the_check_finds_broken_code(source: str, message: str) -> None:
    cell = {"cell_type": "code", "metadata": {}, "source": source, "outputs": [], "execution_count": None}
    settings = cell | {"metadata": {"tags": ["parameters"]}, "source": "DATA = 1"}
    assert check({"cells": [settings, cell | {"source": "from sbml2jax.cli import main"}]}, ("DATA",)) == []
    (problem,) = check({"cells": [settings, cell]}, ("DATA",))
    assert message in problem


def test_the_check_finds_outputs_and_other_parameters() -> None:
    cell = {"cell_type": "code", "metadata": {"tags": ["parameters"]}, "source": "DATA = 1"}
    ran = cell | {"outputs": [{}], "execution_count": 1}
    problems = check({"cells": [ran]}, ("CASE",))
    assert [problem.split()[0] for problem in problems] == ["cell", "parameters"]


def run(path: Path, parameters: str) -> None:
    """Execute the notebook `path` with the source of its cell tagged `parameters` replaced."""
    notebook = nbformat.read(path, as_version=4)
    [cell] = [cell for cell in notebook.cells if "parameters" in cell.metadata.get("tags", [])]
    cell.source = parameters
    NotebookClient(notebook, timeout=900, resources={"metadata": {"path": str(path.parent)}}).execute()


@run_on_request
@pytest.mark.parametrize("model", ["absorption", TESTSUITE_CASES[0]])
def test_walkthrough_runs(model: str) -> None:
    run(NOTEBOOKS / "walkthrough.ipynb", f"MODEL = {model!r}")


@run_on_request
def test_testsuite_walkthrough_runs(tmp_path: Path) -> None:
    """Two cases, merged into a copy of the committed results; the report is written."""
    results = tmp_path / "results.json"
    shutil.copy(NOTEBOOKS.parent / "testsuite" / "results.json", results)
    report = tmp_path / "testsuite.md"
    parameters = [
        f"CASES = {TESTSUITE_CASES!r}",
        "PROCESSES = 2",
        f"RESULTS = {str(results)!r}",
        f"REPORT = {str(report)!r}",
    ]
    run(NOTEBOOKS / "walkthrough_testsuite.ipynb", "\n".join(parameters))
    assert len(json.loads(results.read_text())) == 1823
    assert report.read_text(encoding="utf-8").startswith("# SBML test suite")
