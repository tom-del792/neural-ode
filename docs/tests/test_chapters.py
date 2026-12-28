"""Tests of chapters.py: `python -m unittest discover tests` from docs/."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chapters import CHAPTERS, FIGURES, indent_lists, write_pages  # noqa: E402


class IndentLists(unittest.TestCase):
    def test_math_below_a_bullet_and_a_number(self):
        self.assertEqual(
            indent_lists(
                "* a\n\n  $$\n  x\n  $$\n\n1. b\n\n   $$\n   y\n   $$\n\ntext\n"
            ),
            "* a\n\n    $$\n    x\n    $$\n\n1. b\n\n    $$\n    y\n    $$\n\ntext\n",
        )

    def test_nested_list(self):
        self.assertEqual(
            indent_lists("* a\n  1. b\n\n     $$x$$\n\n  2. c\n* d\n"),
            "* a\n    1. b\n\n        $$x$$\n\n    2. c\n* d\n",
        )

    def test_list_directly_below_text_is_separated(self):
        self.assertEqual(indent_lists("text:\n- a\n- b\n"), "text:\n\n- a\n- b\n")

    def test_item_directly_below_a_paragraph_of_the_item_before(self):
        self.assertEqual(
            indent_lists("* a\n\n  more\n* b\n"), "* a\n\n    more\n\n* b\n"
        )

    def test_fences_and_boxes_stay(self):
        text = "```\n- a\n  b\n```\n\n<div>\n<ul>\n  <li>a</li>\n</ul>\n</div>\n\n**bold** text\n"
        self.assertEqual(indent_lists(text), text)


class WritePages(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.target = self.root / "methodology"

    def test_placeholders_have_the_paths_of_the_chapters(self):
        write_pages(None, self.target)
        self.assertEqual({p.name for p in self.target.iterdir()}, set(CHAPTERS))

    def test_chapters_replace_placeholders_and_the_source_stays(self):
        source = self.root / "source"
        (source / "figures").mkdir(parents=True)
        for name in CHAPTERS:
            (source / name).write_text(f"* {name}\n\n  b\n", encoding="utf-8")
        for name in FIGURES:
            (source / name).write_bytes(b"png")
        before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
        write_pages(None, self.target)
        write_pages(source, self.target)
        for name in CHAPTERS:
            page = (self.target / name).read_text(encoding="utf-8")
            self.assertEqual(page, f"* {name}\n\n    b\n")
        self.assertTrue((self.target / FIGURES[0]).is_file())
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        self.assertEqual(
            len(before), len([p for p in source.rglob("*") if p.is_file()])
        )


if __name__ == "__main__":
    unittest.main()
