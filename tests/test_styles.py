"""
Tests verifying that all CARBONWISE CSS stylesheets live in the dedicated
styles section and load cleanly across views and reports.
"""

import unittest
from pathlib import Path

from src.esg_report_generator import esg_report_generator
from src.style_loader import load_css_text

ROOT_DIR = Path(__file__).resolve().parent.parent


class TestStylesSeparation(unittest.TestCase):
    EXPECTED_STYLE_FILES = [
        "styles/main.css",
        "styles/auth.css",
        "styles/auth_gate.css",
        "styles/hero_3d.css",
        "styles/neural_4d.css",
        "styles/esg_report.css",
        "styles/standalone_app.css",
        "public/styles/keylight_login.css",
    ]

    def test_all_css_files_exist_and_load(self):
        for rel_path in self.EXPECTED_STYLE_FILES:
            full_path = ROOT_DIR / rel_path
            self.assertTrue(full_path.exists(), f"Missing stylesheet: {rel_path}")
            css_text = load_css_text(rel_path)
            self.assertGreater(len(css_text.strip()), 20, f"Empty stylesheet: {rel_path}")

    def test_esg_html_report_embeds_external_stylesheet(self):
        html = esg_report_generator.export_html_report()
        self.assertIn(".kpi-grid", html)
        self.assertIn("goal-status--", html)
        self.assertIn("@media print", html)


if __name__ == "__main__":
    unittest.main()
