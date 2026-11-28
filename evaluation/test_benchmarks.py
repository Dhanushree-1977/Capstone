"""
Benchmark Test Suite for Pytest CI/CD Integration
Wraps evaluate_agent and evaluate_forecaster into standard test cases.
"""

import os
import sys
from pathlib import Path
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluate_agent import run_agent_benchmark
from evaluation.evaluate_forecaster import run_forecaster_evaluation


class TestBenchmarks(unittest.TestCase):

    def test_agent_benchmark_accuracy(self):
        """Ensures agent benchmark maintains >= 90% routing accuracy."""
        results = run_agent_benchmark()
        self.assertGreaterEqual(
            results["accuracy_pct"],
            90.0,
            f"Agent accuracy fell below target: {results['accuracy_pct']}%"
        )
        self.assertEqual(results["correct_tool_count"], results["total_questions"])

    def test_forecaster_competition_metrics(self):
        """Ensures champion forecaster achieves improvement over Naive baseline."""
        results = run_forecaster_evaluation()
        self.assertGreater(
            results["improvement_pct"],
            0.0,
            f"Forecaster did not improve over naive baseline: {results['improvement_pct']}%"
        )
        self.assertIn("champion_name", results)


if __name__ == "__main__":
    unittest.main()
