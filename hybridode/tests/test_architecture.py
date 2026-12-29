"""The architecture of the package: one direction between the five packages and inside `setup/`.

`data/` imports nothing of the package, `setup/` imports `data/`, `tuning/` and `evaluation/` import `setup/`
and `data/` and never each other, `reporting/` is on top and nothing imports it. A variant is named in
`setup/variants/` and in the configuration only: everything else asks the registry (`VariantSpec`).
The tests have the folders of the package.
"""

import ast
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

import hybridode
import hybridode.setup
from hybridode.setup.config import VARIANTS

PACKAGE = Path(hybridode.__file__).parent
SETUP = Path(hybridode.setup.__file__).parent
#: the five packages of the workflow, each of which may import itself and the ones before it in its list
ALLOWED = {
    "data": set(),
    "setup": {"data"},
    "tuning": {"data", "setup"},
    "evaluation": {"data", "setup"},
    "reporting": {"data", "setup", "tuning", "evaluation"},
}
#: the layers of `setup/`, which a module may import from itself and from the layers before it
LAYERS = ("config", "blocks", "variants", "io")
#: what no longer exists
GONE = ("hybridode.mechanistic", "hybridode.shared", "hybridode.setup.nn", "hybridode.setup.seeds")
TESTS = Path(__file__).parent
#: the folders inside the folders of the tests
TEST_FOLDERS = {
    "data": set(),
    "setup": {"blocks", "variants"},
    "tuning": {"fitting"},
    "evaluation": set(),
    "reporting": set(),
}
#: the tests which belong to no single package
TOP_LEVEL_TESTS = {"test_architecture.py", "test_cli.py", "test_walkthrough.py"}


def _imports(path: Path) -> list[str]:
    """The modules which a file imports, from `import x` and `from x import y` (also `x.y` of names)."""
    names = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names += [node.module] + [f"{node.module}.{alias.name}" for alias in node.names]
    return names


def _part(module: str) -> str | None:
    """The package of the workflow which a module `hybridode.<part>...` belongs to."""
    parts = module.split(".")
    return parts[1] if parts[0] == "hybridode" and len(parts) > 1 else None


FILES = sorted(PACKAGE.rglob("*.py"))
SETUP_FILES = sorted(path for path in SETUP.rglob("*.py") if path.name != "__init__.py")


def test_the_package_has_the_five_packages_of_the_workflow() -> None:
    folders = {path.name for path in PACKAGE.iterdir() if path.is_dir() and path.name != "__pycache__"}
    assert folders == set(ALLOWED)


@pytest.mark.parametrize("path", FILES, ids=lambda path: path.relative_to(PACKAGE).as_posix())
def test_a_module_imports_only_the_packages_below_it(path: Path) -> None:
    relative = path.relative_to(PACKAGE)
    mine = relative.parts[0] if len(relative.parts) > 1 else None
    for name in _imports(path):
        assert not name.startswith(GONE), f"{relative} imports {name}"
        part = _part(name)
        if mine in ALLOWED and part in ALLOWED:
            assert part == mine or part in ALLOWED[mine], f"{relative} imports {name}, a package above it"


@pytest.mark.parametrize("path", SETUP_FILES, ids=lambda path: path.relative_to(SETUP).as_posix())
def test_a_module_of_setup_imports_only_downwards(path: Path) -> None:
    relative = path.relative_to(SETUP)
    mine = LAYERS.index(relative.parts[0]) if len(relative.parts) > 1 else 0
    for name in _imports(path):
        parts = name.split(".")
        if parts[:2] == ["hybridode", "setup"] and len(parts) > 2:
            assert LAYERS.index(parts[2]) <= mine, f"{relative} imports {name}, a layer above it"


@pytest.mark.parametrize(
    "path",
    [path for path in FILES if path.parent.name == "reporting"],
    ids=lambda path: path.name,
)
def test_no_module_of_reporting_draws(path: Path) -> None:
    """`reporting/` writes documents: the figures are drawn in `tuning/` and `evaluation/` and put in."""
    drawing = [name for name in _imports(path) if name.split(".")[0] in ("matplotlib", "seaborn")]
    assert drawing == [], f"{path.name} imports {drawing}"


def test_the_layers_are_the_folders_of_setup() -> None:
    folders = {path.name for path in SETUP.iterdir() if path.is_dir() and path.name != "__pycache__"}
    assert folders == set(LAYERS) - {"config"}
    assert (SETUP / "config.py").is_file() and not (SETUP / "seeds.py").exists()


@pytest.mark.parametrize("part", ["tuning", "evaluation", "reporting"])
def test_no_variant_is_named_outside_of_its_own_module(part: str) -> None:
    """The ids of the variants and a `hasattr` on the network are in `setup/variants/` and nowhere else."""
    ids = re.compile("|".join(VARIANTS))
    for path in sorted((PACKAGE / part).rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert not ids.search(node.value) or "\n" in node.value, f"{path.name}: {node.value!r}"
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "hasattr":
                raise AssertionError(f"{path.name}: hasattr on {ast.unparse(node.args[0])}")


def test_the_tests_mirror_the_package() -> None:
    """A test file lies in the folder of the package it tests, a variant has the file `test_<variant>.py`."""

    def folders(directory: Path) -> set[str]:
        return {path.name for path in directory.iterdir() if path.is_dir() and path.name != "__pycache__"}

    assert folders(TESTS) == set(ALLOWED)
    assert {name: folders(TESTS / name) for name in ALLOWED} == TEST_FOLDERS
    assert {path.name for path in TESTS.glob("test_*.py")} == TOP_LEVEL_TESTS
    tested = {path.stem.removeprefix("test_") for path in (TESTS / "setup" / "variants").glob("test_*.py")}
    modules = {path.stem for path in (SETUP / "variants").glob("*.py")} - {"__init__", "base"}
    assert tested == modules


def test_version() -> None:
    assert hybridode.__version__ == "0.1.0"


def test_double_precision() -> None:
    assert jax.config.jax_enable_x64
    assert jnp.asarray(1.0).dtype == jnp.float64
