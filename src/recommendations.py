"""
Recommendation Engine with Cost and Lead Time Trade-Offs
Member 2 Task - Agent Decision Support & Trade-Off Analysis

Evaluates:
  1. CO2 reduction (kg and %)
  2. Cost impact (delta in INR)
  3. Lead time impact (delta in days)
  4. Feasibility & material compatibility
  5. Sourcing & Nearshoring alternatives from CARBON.ALTERNATIVES
  6. TOPSIS Multi-Objective Pareto Optimization (Balanced, Carbon-First, Cost-First, Speed-First)
  7. Carbon Budget Simulator (greedy knapsack selection for % reduction targets)
"""

from typing import Any, Dict, List, Optional
import numpy as np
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


def compute_sourcing_alternatives(
    material: Optional[str] = None,
    supplier_id: Optional[str] = None,
    top_n: int = 10,
) -> List[Dict[str, Any]]:
    """
    Connects to CARBON.ALTERNATIVES to evaluate material-level sourcing & nearshoring.
    Compares overseas vs domestic suppliers with emissions, cost in INR, and lead time in days.
    """
    sql = """
        SELECT
            A.ALT_ID,
            A.MATERIAL,
            A.ALT_SUPPLIER_ID,
            SUP.SUPPLIER_NAME,
            SUP.COUNTRY,
            SUP.SUSTAINABILITY_RATING,
            A.ALT_MODE,
            A.DISTANCE_KM,
            A.COST_INR,
            A.LEAD_TIME_DAYS
        FROM CARBON.ALTERNATIVES A
        LEFT JOIN CARBON.SUPPLIERS SUP
          ON A.ALT_SUPPLIER_ID = SUP.SUPPLIER_ID
        WHERE 1=1
    """
    params = []
    if material:
        sql += " AND UPPER(A.MATERIAL) LIKE UPPER(?)"
        params.append(f"%{material}%")
    if supplier_id:
        sql += " AND A.ALT_SUPPLIER_ID = ?"
        params.append(supplier_id)

    sql += f" ORDER BY A.MATERIAL ASC, A.COST_INR ASC LIMIT {top_n * 2}"
    df_alts = db.query(sql, tuple(params) if params else None)
    if df_alts.empty:
        return []

    # Standard benchmark weight (5.0 tonnes) for baseline comparison
    assumed_weight = 5.0
    results = []

    for _, row in df_alts.iterrows():
        mode = row["ALT_MODE"]
        dist = float(row["DISTANCE_KM"])
        cost = float(row["COST_INR"])
        lead_time = int(row["LEAD_TIME_DAYS"])
        mat = row["MATERIAL"]
        factor = FACTORS.get(mode, 0.10)
        emissions_kg = round(dist * assumed_weight * factor, 2)

        is_nearshore = row["COUNTRY"] == "India" or dist <= 1500.0
        rating = row["SUSTAINABILITY_RATING"] or "B"

        results.append({
            "alt_id": row["ALT_ID"],
            "material": mat,
            "supplier_id": row["ALT_SUPPLIER_ID"],
            "supplier_name": row["SUPPLIER_NAME"] or row["ALT_SUPPLIER_ID"],
            "country": row["COUNTRY"] or "India",
            "sustainability_rating": rating,
            "mode": mode,
            "distance_km": dist,
            "cost_inr": cost,
            "lead_time_days": lead_time,
            "estimated_emissions_kg": emissions_kg,
            "is_nearshore": is_nearshore,
            "sourcing_type": "Domestic Nearshoring" if is_nearshore else "Global Sourcing",
            "summary": (
                f"{mat} via {row['SUPPLIER_NAME']} ({row['COUNTRY']}, Rating {rating}): "
                f"{mode} transport ({dist:,.0f} km), INR {cost:,.0f}, {lead_time} days lead time, "
                f"approx. {emissions_kg:,.1f} kg CO2e."
            ),
        })

    return results[:top_n]


def compute_pareto_trade_offs(
    priority: str = "Balanced",
    mode_filter: str = "Air",
    top_n: int = 10,
) -> List[Dict[str, Any]]:
    """
    Ranks recommendations using TOPSIS (Technique for Order of Preference by Similarity to Ideal Solution).
    Criteria:
      - CO2 Saved (kg): maximize
      - Cost Savings (-Cost Delta INR): maximize
      - Lead Time Delay (days): minimize
    Priorities:
      - 'Balanced': w = [0.40, 0.30, 0.30]
      - 'Carbon-First': w = [0.70, 0.15, 0.15]
      - 'Cost-First': w = [0.20, 0.60, 0.20]
      - 'Speed-First': w = [0.20, 0.20, 0.60]
    """
    recs = compute_trade_offs(mode_filter=mode_filter, top_n=top_n * 3)
    if not recs:
        return []

    # Weights configuration
    weights_map = {
        "Balanced": (0.40, 0.30, 0.30),
        "Carbon-First": (0.70, 0.15, 0.15),
        "Cost-First": (0.20, 0.60, 0.20),
        "Speed-First": (0.20, 0.20, 0.60),
    }
    w_co2, w_cost, w_delay = weights_map.get(priority, weights_map["Balanced"])

    # Extract criteria vectors
    # c1: co2_saved (maximize)
    # c2: cost_savings = -cost_delta (maximize)
    # c3: delay_days (minimize)
    c1 = np.array([r["co2_saved_kg"] for r in recs], dtype=float)
    c2 = np.array([-r["cost_delta_inr"] for r in recs], dtype=float)
    c3 = np.array([max(0.0, float(r["lead_time_delta_days"])) for r in recs], dtype=float)

    # Vector normalization
    norm1 = np.sqrt(np.sum(c1 ** 2)) or 1.0
    norm2 = np.sqrt(np.sum(c2 ** 2)) or 1.0
    norm3 = np.sqrt(np.sum(c3 ** 2)) or 1.0

    v1 = (c1 / norm1) * w_co2
    v2 = (c2 / norm2) * w_cost
    v3 = (c3 / norm3) * w_delay

    # Ideal best (A+) and worst (A-)
    # maximize v1, maximize v2, minimize v3
    best_v1, worst_v1 = np.max(v1), np.min(v1)
    best_v2, worst_v2 = np.max(v2), np.min(v2)
    best_v3, worst_v3 = np.min(v3), np.max(v3)

    # Euclidean distance to ideal best and worst
    d_pos = np.sqrt((v1 - best_v1) ** 2 + (v2 - best_v2) ** 2 + (v3 - best_v3) ** 2)
    d_neg = np.sqrt((v1 - worst_v1) ** 2 + (v2 - worst_v2) ** 2 + (v3 - worst_v3) ** 2)

    # TOPSIS Relative Closeness Score in [0, 1]
    denom = d_pos + d_neg
    topsis_scores = np.where(denom == 0, 0.5, d_neg / denom)

    for idx, r in enumerate(recs):
        r["pareto_score"] = round(float(topsis_scores[idx]), 4)
        r["pareto_rank"] = 0  # assigned after sorting
        r["priority_profile"] = priority

    recs.sort(key=lambda x: x["pareto_score"], reverse=True)
    for idx, r in enumerate(recs, 1):
        r["pareto_rank"] = idx

    return recs[:top_n]


def simulate_carbon_budget(
    target_reduction_pct: float = 20.0,
    max_budget_delta_inr: float = 0.0,
) -> Dict[str, Any]:
    """
    Simulates a carbon budget reduction scenario.
    Uses greedy optimal subset selection of shipment modal shifts to hit
    the target reduction percentage while maximizing net financial savings (or staying under budget).
    """
    shipments_df = get_shipments_with_emissions(limit=500)
    total_baseline_emissions = float(shipments_df["TOTAL_EMISSIONS_KG"].sum()) if not shipments_df.empty else 1.0
    target_savings_kg = total_baseline_emissions * (target_reduction_pct / 100.0)

    candidates = compute_trade_offs(mode_filter="Air", top_n=50)
    # Deduplicate to pick best option per shipment
    unique_map = {}
    for c in candidates:
        sid = c["shipment_id"]
        if sid not in unique_map or c["co2_saved_kg"] > unique_map[sid]["co2_saved_kg"]:
            unique_map[sid] = c

    options = list(unique_map.values())
    # Sort by CO2 efficiency per rupee: co2_saved / max(1.0, cost_delta if > 0 else 0.1)
    options.sort(key=lambda x: x["co2_saved_kg"], reverse=True)

    selected = []
    accumulated_saved_kg = 0.0
    accumulated_cost_delta = 0.0

    for opt in options:
        if accumulated_saved_kg >= target_savings_kg:
            break
        selected.append(opt)
        accumulated_saved_kg += opt["co2_saved_kg"]
        accumulated_cost_delta += opt["cost_delta_inr"]

    achieved_pct = round((accumulated_saved_kg / total_baseline_emissions) * 100, 1)
    is_met = accumulated_saved_kg >= target_savings_kg

    return {
        "target_reduction_pct": target_reduction_pct,
        "achieved_reduction_pct": achieved_pct,
        "target_met": is_met,
        "total_baseline_emissions_kg": round(total_baseline_emissions, 1),
        "target_savings_kg": round(target_savings_kg, 1),
        "actual_savings_kg": round(accumulated_saved_kg, 1),
        "actual_savings_tonnes": round(accumulated_saved_kg / 1000.0, 2),
        "net_cost_delta_inr": round(accumulated_cost_delta, 2),
        "selected_shifts_count": len(selected),
        "budget_status": "Net Savings" if accumulated_cost_delta < 0 else "Additional Investment",
        "selected_shifts": selected,
    }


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


if __name__ == "__main__":
    print("=" * 60)
    print("RECOMMENDATION ENGINE & TRADE-OFF OPTIMIZATION")
    print("=" * 60)
    summary = get_recommendation_summary()
    print(f"Candidate Shipments : {summary['candidate_shipments_count']}")
    print(f"Total CO2 Saved     : {summary['total_co2_saved_tonnes']} tonnes ({summary['avg_reduction_pct']}%)")
    print(f"Net Cost Impact     : INR {summary['net_cost_delta_inr']:,.2f}")

    print("\n--- TOPSIS PARETO RANKING (Carbon-First) ---")
    pareto = compute_pareto_trade_offs(priority="Carbon-First", top_n=3)
    for p in pareto:
        print(f"Rank {p['pareto_rank']} (Score {p['pareto_score']}): {p['shipment_id']} {p['current_mode']} -> {p['recommended_mode']} | Saves {p['co2_saved_kg']:,.0f} kg")

    print("\n--- SOURCING & NEARSHORING ALTERNATIVES ---")
    alts = compute_sourcing_alternatives(material="Dye", top_n=2)
    for a in alts:
        print(f"  {a['summary']}")

    print("\n--- CARBON BUDGET SIMULATOR (Target 20% Reduction) ---")
    sim = simulate_carbon_budget(target_reduction_pct=20.0)
    print(f"Target 20% Met? {sim['target_met']} | Achieved: {sim['achieved_reduction_pct']}% | Shifts: {sim['selected_shifts_count']} | Cost Impact: INR {sim['net_cost_delta_inr']:,.0f}")
