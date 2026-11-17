"""
Recommendation Engine with Cost and Lead Time Trade-Offs
Member 2 Task - Agent Decision Support & Trade-Off Analysis

Evaluates:
  1. CO2 reduction (kg and %)
  2. Cost impact (delta in INR)
  3. Lead time impact (delta in days)
  4. Feasibility & material compatibility
"""

from typing import Any, Dict, List, Optional
import pandas as pd
from src.query_functions import get_shipments_with_emissions, get_alternatives
from src.db import db


# Published standard emission factors (kg CO2e per tonne-km)
FACTORS = {
    "Road": 0.10,
    "Rail": 0.025,
    "Sea": 0.015,
    "Air": 0.60,
}

# Average benchmark costs per tonne-km (INR) and transit speeds
MODE_BENCHMARKS = {
    "Air": {"cost_per_tonne_km": 45.0, "speed_km_day": 3000, "base_days": 1},
    "Road": {"cost_per_tonne_km": 6.5, "speed_km_day": 400, "base_days": 2},
    "Rail": {"cost_per_tonne_km": 3.0, "speed_km_day": 300, "base_days": 3},
    "Sea": {"cost_per_tonne_km": 1.8, "speed_km_day": 250, "base_days": 7},
}


def compute_trade_offs(
    shipment_id: Optional[str] = None,
    mode_filter: Optional[str] = "Air",
    top_n: int = 10,
) -> List[Dict[str, Any]]:
    """
    Computes trade-offs for moving high-emission shipments to greener modes/suppliers.
    Shows: CO2 saved, Cost Delta, Lead Time Delta, and Feasibility.
    """
    shipments_df = get_shipments_with_emissions(limit=500)
    if shipments_df.empty:
        return []

    # Filter to candidate shipments
    if shipment_id:
        target_df = shipments_df[shipments_df["SHIPMENT_ID"] == shipment_id]
    elif mode_filter:
        target_df = shipments_df[shipments_df["TRANSPORT_MODE"].str.upper() == mode_filter.upper()]
    else:
        target_df = shipments_df

    target_df = target_df.sort_values(by="TOTAL_EMISSIONS_KG", ascending=False).head(top_n)

    recommendations = []
    alt_db = get_alternatives()

    for _, row in target_df.iterrows():
        current_mode = str(row["TRANSPORT_MODE"])
        weight_tonnes = float(row["WEIGHT_TONNES"]) if pd.notna(row["WEIGHT_TONNES"]) else 5.0
        distance_km = float(row["DISTANCE_KM"]) if pd.notna(row["DISTANCE_KM"]) else 1500.0
        current_emissions = float(row["TOTAL_EMISSIONS_KG"]) if pd.notna(row["TOTAL_EMISSIONS_KG"]) else (
            distance_km * weight_tonnes * FACTORS.get(current_mode, 0.1)
        )

        current_bench = MODE_BENCHMARKS.get(current_mode, MODE_BENCHMARKS["Road"])
        current_cost = distance_km * weight_tonnes * current_bench["cost_per_tonne_km"]
        current_lead_time = current_bench["base_days"] + int(distance_km / current_bench["speed_km_day"])

        # Determine best greener candidate modes
        candidate_modes = []
        if current_mode == "Air":
            candidate_modes = ["Road", "Rail"]
        elif current_mode == "Road":
            candidate_modes = ["Rail"]
        elif current_mode == "Rail":
            candidate_modes = ["Sea"]

        for cand_mode in candidate_modes:
            factor = FACTORS.get(cand_mode, 0.1)
            cand_bench = MODE_BENCHMARKS.get(cand_mode, MODE_BENCHMARKS["Road"])

            alt_emissions = round(distance_km * weight_tonnes * factor, 2)
            co2_saved = round(current_emissions - alt_emissions, 2)
            pct_saved = round((co2_saved / current_emissions * 100), 1) if current_emissions > 0 else 0

            alt_cost = round(distance_km * weight_tonnes * cand_bench["cost_per_tonne_km"], 2)
            cost_delta = round(alt_cost - current_cost, 2)  # negative means savings!

            alt_lead_time = cand_bench["base_days"] + int(distance_km / cand_bench["speed_km_day"])
            delay_delta = alt_lead_time - current_lead_time

            cost_explanation = f"Saves INR {abs(cost_delta):,.0f}" if cost_delta < 0 else f"+INR {cost_delta:,.0f} extra cost"
            delay_explanation = f"+{delay_delta} days extra lead time" if delay_delta > 0 else f"{abs(delay_delta)} days faster"

            recommendations.append({
                "shipment_id": row["SHIPMENT_ID"],
                "origin": row["ORIGIN"],
                "destination": row["DESTINATION"],
                "weight_tonnes": weight_tonnes,
                "current_mode": current_mode,
                "recommended_mode": cand_mode,
                "current_emissions_kg": round(current_emissions, 2),
                "recommended_emissions_kg": alt_emissions,
                "co2_saved_kg": co2_saved,
                "reduction_pct": pct_saved,
                "cost_delta_inr": cost_delta,
                "lead_time_delta_days": delay_delta,
                "feasibility": "High" if delay_delta <= 5 else "Medium",
                "summary": (
                    f"Switching shipment {row['SHIPMENT_ID']} from {current_mode} to {cand_mode} "
                    f"saves {co2_saved:,.1f} kg CO2 ({pct_saved}%), {cost_explanation}, with {delay_explanation}."
                ),
            })

    return recommendations


def get_recommendation_summary() -> Dict[str, Any]:
    """Generates an executive portfolio-level summary of total reduction potential."""
    recs = compute_trade_offs(mode_filter="Air", top_n=50)
    if not recs:
        return {"total_potential_savings_kg": 0, "avg_reduction_pct": 0, "net_cost_savings_inr": 0}

    # Pick the primary road/rail alternative for each unique shipment
    unique_recs = {}
    for r in recs:
        sid = r["shipment_id"]
        if sid not in unique_recs or r["co2_saved_kg"] > unique_recs[sid]["co2_saved_kg"]:
            unique_recs[sid] = r

    selected = list(unique_recs.values())
    total_co2_saved = sum(r["co2_saved_kg"] for r in selected)
    net_cost_delta = sum(r["cost_delta_inr"] for r in selected)
    avg_reduction_pct = sum(r["reduction_pct"] for r in selected) / len(selected) if selected else 0
    avg_delay_days = sum(r["lead_time_delta_days"] for r in selected) / len(selected) if selected else 0

    return {
        "candidate_shipments_count": len(selected),
        "total_co2_saved_tonnes": round(total_co2_saved / 1000.0, 2),
        "total_co2_saved_kg": round(total_co2_saved, 1),
        "avg_reduction_pct": round(avg_reduction_pct, 1),
        "net_cost_delta_inr": round(net_cost_delta, 2),
        "avg_delay_days": round(avg_delay_days, 1),
        "top_recommendations": selected[:5],
    }
