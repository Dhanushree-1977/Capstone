"""
What-If Carbon Simulation Engine
Enables interactive supply chain scenario modeling:
  - Transport mode switching (Air, Road, Rail, Sea)
  - Distance & Route corridor alterations
  - Payload quantity & weight scaling
  - Supplier switching & nearshoring
  - Multi-scenario comparative trade-off evaluation (CO2 saved, Cost delta, Lead time delta)
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.db import db
from src.recommendations import FACTORS, MODE_BENCHMARKS


class WhatIfSimulator:
    """
    Simulation engine for testing decarbonization hypotheses and multi-criteria trade-offs.
    All outputs are explicitly labeled as scenario simulation estimates.
    """

    def simulate_single(
        self,
        current_mode: str,
        simulated_mode: str,
        weight_tonnes: float,
        distance_km: float,
        current_cost_inr: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Simulates emissions, cost delta, and lead-time impact for a single transport leg."""
        cur_mode = current_mode.capitalize()
        sim_mode = simulated_mode.capitalize()

        cur_factor = FACTORS.get(cur_mode, 0.10)
        sim_factor = FACTORS.get(sim_mode, 0.10)

        cur_emissions = round(distance_km * weight_tonnes * cur_factor, 2)
        sim_emissions = round(distance_km * weight_tonnes * sim_factor, 2)

        co2_saved_kg = round(cur_emissions - sim_emissions, 2)
        reduction_pct = round((co2_saved_kg / cur_emissions * 100), 1) if cur_emissions > 0 else 0.0

        # Cost and Lead-Time Benchmarks
        cur_bench = MODE_BENCHMARKS.get(cur_mode, MODE_BENCHMARKS["Road"])
        sim_bench = MODE_BENCHMARKS.get(sim_mode, MODE_BENCHMARKS["Road"])

        cur_bench_cost = current_cost_inr if current_cost_inr else (distance_km * weight_tonnes * cur_bench["cost_per_tonne_km"])
        sim_bench_cost = distance_km * weight_tonnes * sim_bench["cost_per_tonne_km"]
        cost_delta_inr = round(sim_bench_cost - cur_bench_cost, 2)

        cur_lead_days = cur_bench["base_days"] + int(distance_km / cur_bench["speed_km_day"])
        sim_lead_days = sim_bench["base_days"] + int(distance_km / sim_bench["speed_km_day"])
        lead_time_delta_days = sim_lead_days - cur_lead_days

        feasibility = "High" if lead_time_delta_days <= 5 else ("Medium" if lead_time_delta_days <= 12 else "Low")

        return {
            "current_mode": cur_mode,
            "simulated_mode": sim_mode,
            "weight_tonnes": weight_tonnes,
            "distance_km": distance_km,
            "current_emissions_kg": cur_emissions,
            "simulated_emissions_kg": sim_emissions,
            "co2_saved_kg": co2_saved_kg,
            "savings_kg": co2_saved_kg,
            "reduction_pct": reduction_pct,
            "current_cost_inr": round(cur_bench_cost, 2),
            "simulated_cost_inr": round(sim_bench_cost, 2),
            "cost_delta_inr": cost_delta_inr,
            "current_lead_time_days": cur_lead_days,
            "simulated_lead_time_days": sim_lead_days,
            "lead_time_delta_days": lead_time_delta_days,
            "feasibility": feasibility,
            "provenance": "What-If Simulation Estimate (Non-Measured)",
        }

    def simulate_portfolio_scenario(
        self,
        air_shift_target_pct: float = 25.0,
        target_replacement_mode: str = "Rail",
        tonnage_growth_pct: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Simulates portfolio-level decarbonization across company-wide historical shipments:
          - Shifts a percentage of Air freight shipments to target replacement mode
          - Applies potential tonnage demand growth or reduction
        """
        sql = """
            SELECT
                S.SHIPMENT_ID,
                S.TRANSPORT_MODE,
                S.DISTANCE_KM,
                S.WEIGHT_TONNES,
                R.TOTAL_EMISSIONS_KG
            FROM CARBON.SHIPMENTS S
            JOIN CARBON.EMISSION_RESULTS R
              ON S.SHIPMENT_ID = R.SHIPMENT_ID
            WHERE S.DISTANCE_KM IS NOT NULL
              AND S.WEIGHT_TONNES IS NOT NULL
        """
        df = db.query(sql)
        if df.empty:
            return {"status": "NO_DATA"}

        baseline_total_kg = df["TOTAL_EMISSIONS_KG"].sum()
        baseline_air_kg = df[df["TRANSPORT_MODE"] == "Air"]["TOTAL_EMISSIONS_KG"].sum()

        # Air shipments eligible for modal shift
        df_air = df[df["TRANSPORT_MODE"] == "Air"].copy()
        n_shift = int(len(df_air) * (air_shift_target_pct / 100.0))
        df_shifted = df_air.sort_values(by="TOTAL_EMISSIONS_KG", ascending=False).head(n_shift)

        sim_factor = FACTORS.get(target_replacement_mode, 0.025)
        scale_tonnage = 1.0 + (tonnage_growth_pct / 100.0)

        # Calculate new emissions for shifted shipments
        shifted_new_kg = (
            df_shifted["DISTANCE_KM"] * (df_shifted["WEIGHT_TONNES"] * scale_tonnage) * sim_factor
        ).sum()
        shifted_orig_kg = df_shifted["TOTAL_EMISSIONS_KG"].sum()
        co2_saved_kg = max(0.0, shifted_orig_kg - shifted_new_kg)

        new_portfolio_total_kg = max(0.0, (baseline_total_kg * scale_tonnage) - co2_saved_kg)
        achieved_reduction_pct = round(
            (co2_saved_kg / (baseline_total_kg * scale_tonnage) * 100) if baseline_total_kg > 0 else 0.0,
            1,
        )

        # Cost delta
        air_bench_cost = df_shifted["DISTANCE_KM"] * df_shifted["WEIGHT_TONNES"] * MODE_BENCHMARKS["Air"]["cost_per_tonne_km"]
        rep_bench_cost = (
            df_shifted["DISTANCE_KM"]
            * df_shifted["WEIGHT_TONNES"]
            * MODE_BENCHMARKS.get(target_replacement_mode, MODE_BENCHMARKS["Rail"])["cost_per_tonne_km"]
        )
        cost_savings_inr = (air_bench_cost - rep_bench_cost).sum()

        return {
            "baseline_total_tonnes": round(baseline_total_kg / 1000.0, 2),
            "simulated_total_tonnes": round(new_portfolio_total_kg / 1000.0, 2),
            "air_shift_target_pct": air_shift_target_pct,
            "target_replacement_mode": target_replacement_mode,
            "shipments_shifted_count": n_shift,
            "total_co2_saved_tonnes": round(co2_saved_kg / 1000.0, 2),
            "portfolio_reduction_pct": achieved_reduction_pct,
            "estimated_cost_savings_inr": round(float(cost_savings_inr), 2),
            "provenance": "What-If Simulation Estimate (Non-Measured)",
        }

    def compare_multiple_scenarios(
        self,
        weight_tonnes: float,
        distance_km: float,
        current_mode: str = "Air",
    ) -> List[Dict[str, Any]]:
        """Simulates all 4 alternative modes side-by-side for scenario comparison."""
        modes = ["Air", "Road", "Rail", "Sea"]
        scenarios = []
        for m in modes:
            res = self.simulate_single(
                current_mode=current_mode,
                simulated_mode=m,
                weight_tonnes=weight_tonnes,
                distance_km=distance_km,
            )
            scenarios.append({
                "Scenario": f"Option: {m}",
                "Transport Mode": m,
                "Emissions (kg CO2e)": res["simulated_emissions_kg"],
                "Carbon Saved (kg)": res["co2_saved_kg"],
                "Reduction (%)": res["reduction_pct"],
                "Estimated Cost (INR)": res["simulated_cost_inr"],
                "Lead Time (Days)": res["simulated_lead_time_days"],
                "Feasibility": res["feasibility"],
            })
        return scenarios


# Global singleton instance
simulator = WhatIfSimulator()
what_if_simulator = simulator


if __name__ == "__main__":
    print("=" * 60)
    print("  WHAT-IF CARBON SIMULATION DEMO")
    print("=" * 60)
    sim = simulator.simulate_single("Air", "Rail", weight_tonnes=10.0, distance_km=2500.0)
    print(f"Air -> Rail (10t, 2500km):")
    print(f"  Current Emissions   : {sim['current_emissions_kg']:,} kg")
    print(f"  Simulated Emissions : {sim['simulated_emissions_kg']:,} kg")
    print(f"  Avoided Carbon      : {sim['co2_saved_kg']:,} kg ({sim['reduction_pct']}%)")
    print(f"  Cost Delta          : INR {sim['cost_delta_inr']:,}")
    print(f"  Lead Time Delta     : +{sim['lead_time_delta_days']} days ({sim['feasibility']} feasibility)\n")

    port = simulator.simulate_portfolio_scenario(air_shift_target_pct=30.0, target_replacement_mode="Rail")
    print(f"Portfolio Simulation (30% Air to Rail):")
    print(f"  Avoided Carbon: {port['total_co2_saved_tonnes']} tonnes ({port['portfolio_reduction_pct']}% portfolio cut)")
    print(f"  Cost Savings  : INR {port['estimated_cost_savings_inr']:,.0f}")
