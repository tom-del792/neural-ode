"""The API reference has every module of the two packages, and nothing which does not exist."""

import re
import unittest
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]
SOURCES = {
    name: DOCS.parent / name / "src" / name for name in ("sbml2jax", "hybridode")
}


def modules(root: Path) -> set[str]:
    """The dotted names of the modules below a package, without the `__init__.py`."""
    return {
        ".".join((root.name, *path.relative_to(root).with_suffix("").parts))
        for path in root.rglob("*.py")
        if path.name != "__init__.py"
    }


def packages(root: Path) -> set[str]:
    """The dotted names of a package and its subpackages."""
    return {
        ".".join((root.name, *path.parent.relative_to(root).parts))
        for path in root.rglob("__init__.py")
    }


def directives() -> list[str]:
    """The names after `:::` on all pages of the API reference."""
    return [
        name
        for page in sorted((DOCS / "content" / "api").glob("*.md"))
        for name in re.findall(r"^::: (\S+)", page.read_text("utf-8"), re.MULTILINE)
    ]


class ApiReference(unittest.TestCase):
    def test_every_module_is_shown(self):
        for name, root in SOURCES.items():
            with self.subTest(name):
                found = modules(root)
                self.assertGreater(len(found), 10)
                self.assertEqual(sorted(found - set(directives())), [])

    def test_every_directive_exists(self):
        known = set().union(*(modules(r) | packages(r) for r in SOURCES.values()))
        self.assertEqual(sorted(set(directives()) - known), [])

    def test_no_module_is_shown_twice(self):
        names = directives()
        self.assertEqual(sorted({n for n in names if names.count(n) > 1}), [])


if __name__ == "__main__":
    unittest.main()
