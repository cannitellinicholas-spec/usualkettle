"""UK-242. Distinguish historical GDN summaries and sourced measurements."""
import copy
import json
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
spec = spec_from_file_location("gdn_charts", ROOT / "tools" / "gen_charts.py")
charts = module_from_spec(spec)
spec.loader.exec_module(charts)


class GdnEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.data = copy.deepcopy(charts.DEFAULT_LAUNCH_DATA)
        self.gdn = self.data["gdn_43"]

    def render(self):
        return charts.render_gdn_43_speedups(self.data)

    def test_archived_plot_uses_only_aggregate(self):
        self.assertNotIn("shape_speedups", self.gdn)
        svg = self.render()
        self.assertEqual(svg, (ROOT / "docs" / "charts" / "gdn_43_speedups.svg").read_text(encoding="utf-8"))
        self.assertIn("Archived summary", svg)
        self.assertIn("43 of 43", svg)
        self.assertIn("1.08× to 1.77×", svg)
        self.assertFalse(ET.fromstring(svg).findall(".//{*}circle"))

    def test_legacy_unsourced_curve_is_ignored(self):
        svg = self.render()
        self.gdn["shape_speedups"] = [round(1.08 + 0.69 * x / 42, 3) for x in range(43)]
        self.assertEqual(svg, self.render())

    def test_sourced_samples_replace_claims_and_escape_label(self):
        self.gdn.update(shape_speedups=[1.75, 0.5, 1, 0.95], shape_source="test <fixture> & control")
        report = json.loads(json.dumps(self.data))
        previous = copy.deepcopy(self.data)
        charts.merge_trueline_report(self.data, report)
        svg = self.render()
        self.assertEqual(self.data, previous)
        self.assertIn("1 of 4 shapes", svg)
        self.assertIn("0.5× to 1.75×", svg)
        self.assertIn("test &lt;fixture&gt; &amp; control", svg)
        self.assertNotIn("43/43", svg)
        self.assertEqual(len(ET.fromstring(svg).findall(".//{*}circle")), 4)

    def test_missing_or_invalid_supplied_samples_fail(self):
        for sample in ([], None, [True], ["1.5"], [0], [-1], [float("nan")],
                       [float("inf")], [1.5] * 129):
            self.gdn.update(shape_source="fixture", shape_speedups=sample)
            with self.subTest(sample=sample), self.assertRaises(ValueError):
                self.render()
        self.gdn.update(shape_source=" ", shape_speedups=[1.0])
        with self.assertRaises(ValueError):
            self.render()

    def test_inconsistent_aggregates_fail(self):
        for update in ({"wins": 42}, {"wins": 44}, {"total": 0}, {"min_speedup": 2},
                       {"max_speedup": float("inf")}, {"wins": True}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                charts._gdn_summary(dict(self.gdn, **update))
