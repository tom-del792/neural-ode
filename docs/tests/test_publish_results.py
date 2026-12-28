"""Tests of publish_results.py on synthetic reports, with the keys of real ones."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import publish_results
from publish_results import Refused, publish

SEEDS = [1001, 1002, 1003, 1004, 1005]


def spread(values):
    mean = sum(values) / len(values)
    return {
        "mean": mean,
        "std": 0.01 if len(values) > 1 else float("nan"),
        "values": values,
    }


def document(variant="b_simple_nn", demonstration=False, less_tuned=False, **other):
    trained = variant != "a_mechanistic"
    seeds = SEEDS if trained else []
    values = [0.11, 0.12, 0.13, 0.14, 0.15] if trained else [0.001]
    return {
        "created": "2026-12-20T10:00:00+01:00",
        "data": "absorption",
        "variant": variant,
        "commit": "175899c65c07c85be2a41c38e90672694cd53af2",
        "uncommitted_changes": False,
        "device": "cpu",
        "dataset_hash": "f18e2ede5b",
        "regime": "noisy",
        "observed": "full",
        "status": {
            "demonstration": demonstration,
            "reasons": ["2 final runs, the protocol has 5"] if demonstration else [],
            "less_tuned": less_tuned,
        },
        "tuning_spent": {"studies": 3, "trials": 120, "seconds": 5400.0},
        "claims": [
            {
                "claim": "Reproduces the mechanistic system",
                "questions": "RQ1",
                "comparator": "variant A",
                "evidence": "error |y| 0.13, limit 0.1",
                "verdict": "not supported",
            }
        ],
        "summary": {
            "seeds": seeds,
            "runs": len(values),
            "n_subjects": 102,
            "observables": {
                "C": {"nrmse_truth": spread(values), "fold.gmfe": spread([1.2])}
            },
            "evaluation": {
                "surrogate.violations.share": spread([0.05]),
                "uncertainty.measurement.pooled.nll": spread([0.35]),
                "uncertainty.measurement.pooled.coverage.0.8": spread([0.79]),
            },
        },
    } | other


class Publish(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.reports = Path(folder.name) / "reports"
        self.docs = Path(folder.name) / "docs"
        self.docs.mkdir()

    def report(self, content, name=None):
        folder = self.reports / (
            name or f"20261220-100000--{content['variant']}--absorption"
        )
        folder.mkdir(parents=True)
        (folder / "report.json").write_text(json.dumps(content), encoding="utf-8")
        for figure in ("curves.png", "study1--grad-norm.png"):
            (folder / figure).write_bytes(b"png")
        return folder

    def comparison(self, documents, left_out=""):
        folders = [self.report(d) for d in documents]
        names = ", ".join(f"`{f.name}`" for f in folders)
        links = "\n".join(
            f"| {d['variant']} | 0.13 +- 0.01 | [{d['variant']}](../{f.name}/report.md#per-seed-values) |"
            for d, f in zip(documents, folders, strict=True)
        )
        folder = self.reports / "20261220-110000--comparison--absorption"
        folder.mkdir()
        text = (
            "# Comparison of the variants on absorption\n\n"
            f"- created 2026-12-20T11:00:00+01:00, from the reports of {names}\n"
            "- a cell `a +- b` is the mean; the value of each run is behind the link in the last column\n"
            f"{left_out}\n"
            "## 1. Purely data-driven surrogates B to E against A\n\n### Accuracy\n\n"
            "| variant | normalized RMSE C | per-seed values |\n| --- | --- | --- |\n"
            f"{links}\n\n### Verdicts on the claims\n\n| claim | b |\n| --- | --- |\n\n"
            "## 2. Mechanistic-neural hybrids F to I\n\nNo hybrid variant is implemented yet: empty.\n"
        )
        (folder / "comparison.md").write_text(text, encoding="utf-8")
        return folder

    def assert_nothing_written(self):
        self.assertEqual(list(self.docs.rglob("*")), [])

    def test_full_run(self):
        path = publish(self.report(document()), self.docs)
        self.assertEqual(path, self.docs / "results/absorption--noisy--b_simple_nn.md")
        text = path.read_text(encoding="utf-8")
        self.assertNotIn("DEMONSTRATION", text)
        for part in (
            "| `C` | 1.2 | - | - | 0.13 ± 0.01 |",
            "| 3 | share of test patients with a violation | 0.05 |",
            "| measurement | 0.35 | - | 0.79 |",
            "error \\|y\\| 0.13",
            "0.11, 0.12, 0.13, 0.14, 0.15",
        ):
            self.assertIn(part, text)

    def test_provenance_is_complete(self):
        text = publish(self.report(document()), self.docs).read_text(encoding="utf-8")
        row = text.splitlines()[-1]
        for part in (
            "175899c65c07c85be2a41c38e90672694cd53af2",
            "f18e2ede5b",
            "`noisy`, observed `full`",
            "1001, 1002, 1003, 1004, 1005",
            "3 studies, 120 trials, 90.0 min",
        ):
            self.assertIn(part, row)
        self.assertNotIn("uncommitted", row)

    def test_uncommitted_changes_are_shown(self):
        path = publish(self.report(document(uncommitted_changes=True)), self.docs)
        self.assertIn("with uncommitted changes", path.read_text(encoding="utf-8"))

    def test_only_the_key_figures(self):
        path = publish(self.report(document()), self.docs)
        images = self.docs / "content/images/results/absorption--noisy--b_simple_nn"
        self.assertEqual([p.name for p in images.iterdir()], ["curves.png"])
        link = "(../images/results/absorption--noisy--b_simple_nn/curves.png)"
        self.assertIn(link, path.read_text(encoding="utf-8"))

    def test_large_figure_is_refused(self):
        folder = self.report(document())
        size = publish_results.MAX_KB * 1024
        (folder / "curves.png").write_bytes(b"0" * (size + 1))
        with self.assertRaisesRegex(Refused, "curves.png is larger"):
            publish(folder, self.docs)
        self.assert_nothing_written()
        (folder / "curves.png").write_bytes(b"0" * size)
        publish(folder, self.docs)

    def test_reduced_runs_are_refused(self):
        for status in ({"demonstration": True}, {"less_tuned": True}):
            with self.subTest(status):
                folder = self.report(document(**status), name="-".join(status))
                with self.assertRaises(Refused):
                    publish(folder, self.docs)
                self.assert_nothing_written()

    def test_report_without_status_is_refused(self):
        with self.assertRaisesRegex(Refused, "status"):
            publish(self.report(document(status={})), self.docs, allow=True)

    def test_allowed_demonstration_has_a_banner_and_its_own_slot(self):
        result = publish(self.report(document(), name="full"), self.docs)
        before = result.read_bytes()
        folder = self.report(document(demonstration=True, less_tuned=True))
        path = publish(folder, self.docs, allow=True)
        self.assertEqual(path.name, "demonstration--absorption--noisy--b_simple_nn.md")
        self.assertEqual(result.read_bytes(), before)
        text = path.read_text(encoding="utf-8")
        self.assertIn('!!! danger "DEMONSTRATION', text.split("**Accuracy")[0])
        self.assertIn("2 final runs, the protocol has 5", text)
        self.assertIn("no study chose its setting", text)

    def test_projected_data_have_their_own_slot(self):
        path = publish(self.report(document(observed="projected")), self.docs)
        self.assertEqual(path.name, "absorption--noisy-projected--b_simple_nn.md")

    def test_comparison(self):
        left_out = "- **left out as demonstrations**: c_spline (2 final runs)\n"
        folder = self.comparison([document("a_mechanistic"), document()], left_out)
        path = publish(folder, self.docs)
        self.assertEqual(path.name, "absorption--noisy--comparison.md")
        text = path.read_text(encoding="utf-8")
        self.assertIn("left out as demonstrations", text)
        self.assertIn("| variant | normalized RMSE C |\n| --- | --- |\n", text)
        self.assertIn("| b_simple_nn | 0.13 ± 0.01 |\n", text)
        self.assertIn("`a_mechanistic` | `175899c65c07", text)
        for part in ("report.md", "+-", "\n#", "No hybrid variant"):
            self.assertNotIn(part, text)

    def test_comparison_with_a_less_tuned_variant_is_refused(self):
        folder = self.comparison([document("a_mechanistic"), document(less_tuned=True)])
        with self.assertRaisesRegex(Refused, "less tuned"):
            publish(folder, self.docs)
        self.assert_nothing_written()
        path = publish(folder, self.docs, allow=True)
        self.assertIn("DEMONSTRATION", path.read_text(encoding="utf-8"))

    def test_comparison_of_the_reference_alone_is_refused(self):
        folder = self.comparison([document("a_mechanistic")])
        with self.assertRaisesRegex(Refused, "no trained variant"):
            publish(folder, self.docs, allow=True)

    def test_comparison_without_its_reports_is_refused(self):
        folder = self.comparison([document("a_mechanistic"), document()])
        (self.reports / "20261220-100000--b_simple_nn--absorption/report.json").unlink()
        with self.assertRaisesRegex(Refused, "no report.json"):
            publish(folder, self.docs)

    def test_exit_code(self):
        folder = self.report(document(demonstration=True))
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(publish_results.main([str(folder)]), 1)
        self.assertIn("refused", err.getvalue())


if __name__ == "__main__":
    unittest.main()
