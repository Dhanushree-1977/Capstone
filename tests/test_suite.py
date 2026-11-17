"""
Test Suite for Member 2 Deliverables (Standard Library unittest)
Verifies database access, agent routing, forecaster, trade-offs, and MLOps checks.
"""

import unittest
from src.db import db
from src.query_functions import get_shipments_with_emissions, get_hotspots, get_forecasts
from src.recommendations import compute_trade_offs, get_recommendation_summary
from agent.agent import agent_instance
from ml.forecaster import train_and_evaluate_forecaster, generate_future_forecasts
from mlops.drift_check import run_data_quality_check, run_drift_check


class TestMember2Deliverables(unittest.TestCase):
    def test_database_queries(self):
        df = get_shipments_with_emissions(limit=10)
        self.assertFalse(df.empty, "Shipments query should return rows")
        self.assertIn("TOTAL_EMISSIONS_KG", df.columns)

    def test_hotspots_detection(self):
        hotspots = get_hotspots(top_n=3)
        self.assertGreater(hotspots["total_emissions_kg"], 0)
        self.assertIn("top_mode", hotspots)
        self.assertIn("air_share_pct", hotspots)

    def test_trade_off_recommendations(self):
        recs = compute_trade_offs(mode_filter="Air", top_n=5)
        self.assertGreater(len(recs), 0, "Should generate recommendations for air shipments")
        first = recs[0]
        self.assertGreater(first["co2_saved_kg"], 0, "Should save positive CO2")
        self.assertIn("cost_delta_inr", first)
        self.assertIn("lead_time_delta_days", first)

    def test_portfolio_summary(self):
        summary = get_recommendation_summary()
        self.assertGreater(summary["candidate_shipments_count"], 0)
        self.assertGreater(summary["total_co2_saved_tonnes"], 0)

    def test_forecaster(self):
        res = train_and_evaluate_forecaster()
        self.assertIn("baseline_metrics", res)
        self.assertIn("model_metrics", res)
        df_fc = generate_future_forecasts(periods=2, save_to_db=False)
        self.assertEqual(len(df_fc), 2)
        self.assertIn("PREDICTED_KG", df_fc.columns)

    def test_agent_execution(self):
        res = agent_instance.execute_query("How can we reduce our emissions from air freight?")
        self.assertEqual(res["tool_used"], "find_alternatives")
        self.assertGreater(len(res["answer"]), 50)
        self.assertGreaterEqual(res["response_ms"], 0)

    def test_data_quality_and_drift(self):
        dq = run_data_quality_check()
        self.assertGreaterEqual(dq["data_quality_pass_rate_pct"], 95.0)
        drift = run_drift_check()
        self.assertIn("metrics", drift)


if __name__ == "__main__":
    unittest.main()
