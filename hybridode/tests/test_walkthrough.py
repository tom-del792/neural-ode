"""The walk-through notebook runs for the data and networks of `configs/` and is committed without outputs.

The data and the network are set by replacing the cell tagged `parameters`. The generated files
go to the temporary `HYBRIDODE_RUNS` of the test; the apixaban model is
downloaded once, as in `test_apixaban.py`.
"""

import json
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

from .conftest import PAIRS

NOTEBOOK = Path(__file__).parents[1] / "notebooks" / "walkthrough_warmup.ipynb"


@pytest.mark.parametrize(("data", "network"), PAIRS)
def test_walkthrough_runs(data: str, network: str) -> None:
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    [cell] = [cell for cell in notebook.cells if "parameters" in cell.metadata.get("tags", [])]
    cell.source = f"DATA = {data!r}\nNETWORK = {network!r}"
    NotebookClient(notebook, timeout=1800, resources={"metadata": {"path": str(NOTEBOOK.parent)}}).execute()


def test_walkthrough_has_no_outputs() -> None:
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        assert not cell.get("outputs") and cell.get("execution_count") is None, cell["id"]
