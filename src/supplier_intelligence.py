"""
Supplier Sustainability Intelligence Module
Provides multi-dimensional supplier performance evaluations:
  - Emission intensity (kg CO2e per tonne-km and per shipment)
  - Data completeness scoring
  - Modal distribution breakdown
  - Comprehensive Sustainability Index Score (0-100)
  - Head-to-head supplier comparative benchmarking
  - Actionable supplier sustainability recommendations
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.db import db


def get_supplier_scorecards() -> List[Dict[str, Any]]:
    """
    Computes rigorous supplier sustainability performance scorecards across all active suppliers.
    """
    sql = """
        SELECT
            SUP.SUPPLIER_ID,
            SUP.SUPPLIER_NAME,
            SUP.COUNTRY,
            SUP.REGION,
            SUP.SUSTAINABILITY_RATING,
            S.SHIPMENT_ID,
            S.TRANSPORT_MODE,
            S.DISTANCE_KM,
            S.WEIGHT_TONNES,
            S.FUEL_LITRES,
            R.TOTAL_EMISSIONS_KG,
            R.EMISSIONS_PER_TONNE_KM
        FROM CARBON.SUPPLIERS SUP
        LEFT JOIN CARBON.SHIPMENTS S
          ON SUP.SUPPLIER_ID = S.SUPPLIER_ID
        LEFT JOIN CARBON.EMISSION_RESULTS R
          ON S.SHIPMENT_ID = R.SHIPMENT_ID
    """
    df = db.query(sql)
    if df.empty:
        return []

    # Portfolio totals for share calculation
    total_portfolio_emissions = df["TOTAL_EMISSIONS_KG"].sum() or 1.0

    scorecards = []
    for sup_id, group in df.groupby("SUPPLIER_ID"):
        first = group.iloc[0]
        sup_name = str(first["SUPPLIER_NAME"] or sup_id)
        country = str(first["COUNTRY"] or "Global")
        region = str(first["REGION"] or "Global")
        rating = str(first["SUSTAINABILITY_RATING"] or "B")

        valid_shipments = group[group["SHIPMENT_ID"].notna()]
        shipment_count = len(valid_shipments)
        total_tonnes = float(group["WEIGHT_TONNES"].sum() or 0.0)
        total_emissions_kg = float(group["TOTAL_EMISSIONS_KG"].sum() or 0.0)
        portfolio_share_pct = round((total_emissions_kg / total_portfolio_emissions * 100), 1)

        # Emission intensity per tonne-km
        valid_tkm = (group["DISTANCE_KM"] * group["WEIGHT_TONNES"]).sum()
        avg_intensity = float(group["EMISSIONS_PER_TONNE_KM"].mean() or 0.10)
        avg_per_shipment = round(total_emissions_kg / shipment_count, 1) if shipment_count > 0 else 0.0

        # Data completeness
        non_null_dist = group["DISTANCE_KM"].notna().sum()
        non_null_wt = group["WEIGHT_TONNES"].notna().sum()
        non_null_fuel = group["FUEL_LITRES"].notna().sum()
        completeness_pct = round(
            ((non_null_dist + non_null_wt + non_null_fuel) / max(1, shipment_count * 3)) * 100,
            1,
        )

        # Mode distribution
        mode_counts = group["TRANSPORT_MODE"].value_counts(normalize=True).to_dict()
        air_share = round(mode_counts.get("Air", 0.0) * 100, 1)
        road_share = round(mode_counts.get("Road", 0.0) * 100, 1)
        rail_share = round(mode_counts.get("Rail", 0.0) * 100, 1)
        sea_share = round(mode_counts.get("Sea", 0.0) * 100, 1)

        # Composite Sustainability Score (0 - 100)
        # Rating score: A=35, B=25, C=10
        rating_pts = 35.0 if rating == "A" else (25.0 if rating == "B" else 10.0)
        # Completeness score: up to 25 pts
        comp_pts = (completeness_pct / 100.0) * 25.0
        # Mode cleanliness score (penalizes high air share): up to 40 pts
        mode_clean_pts = max(0.0, 40.0 - (air_share * 0.40))
        composite_score = round(rating_pts + comp_pts + mode_clean_pts, 1)

        is_high_emitter = (total_emissions_kg > 400000.0) or (air_share > 50.0)

        # Recommendations
        recs = []
        if air_share > 40.0:
            recs.append(f"Negotiate multi-modal freight agreement to shift {air_share}% air shipments to surface corridors.")
        if completeness_pct < 90.0:
            recs.append("Mandate automated API EDI integration to eliminate missing distance and fuel logs.")
        if rating == "C":
            recs.append("Initiate supplier ESG corrective action program to improve facility environmental practices.")
        if not recs:
            recs.append("Maintain exemplary green corridor compliance and explore preferential carrier volume discounts.")

        scorecards.append({
            "supplier_id": sup_id,
            "supplier_name": sup_name,
            "country": country,
            "region": region,
            "sustainability_rating": rating,
            "shipment_count": shipment_count,
            "total_tonnes": round(total_tonnes, 1),
            "total_emissions_kg": round(total_emissions_kg, 1),
            "total_emissions_tonnes": round(total_emissions_kg / 1000.0, 2),
            "portfolio_share_pct": portfolio_share_pct,
            "avg_emission_intensity": round(avg_intensity, 4),
            "avg_emissions_per_shipment": avg_per_shipment,
            "data_completeness_pct": completeness_pct,
            "air_share_pct": air_share,
            "road_share_pct": road_share,
            "rail_share_pct": rail_share,
            "sea_share_pct": sea_share,
            "sustainability_score": composite_score,
            "is_high_emitter": is_high_emitter,
            "recommendations": recs,
        })

    # Sort descending by emissions
    scorecards.sort(key=lambda x: x["total_emissions_kg"], reverse=True)
    return scorecards


def compare_suppliers(*supplier_ids) -> Dict[str, Any]:
    """
    Compares selected suppliers side-by-side.
    Accepts two supplier IDs (or names) or an iterable of IDs.
    Returns a dictionary structured for UI and reporting with supplier_a, supplier_b,
    and comparison_summary, while also supporting list-like indexing and iteration.
    """
    flat_ids = []
    for item in supplier_ids:
        if isinstance(item, (list, tuple, set)):
            flat_ids.extend([str(x) for x in item])
        elif item is not None:
            flat_ids.append(str(item))

    all_cards = get_supplier_scorecards()
    if not all_cards:
        return {"error": "No supplier scorecards available"}

    card_map = {c["supplier_id"]: c for c in all_cards}
    card_map.update({c["supplier_name"]: c for c in all_cards})

    card_a = None
    card_b = None

    if len(flat_ids) >= 1 and flat_ids[0] in card_map:
        card_a = card_map[flat_ids[0]]
    if len(flat_ids) >= 2 and flat_ids[1] in card_map:
        card_b = card_map[flat_ids[1]]

    # Fallbacks if IDs not found
    if not card_a and len(all_cards) > 0:
        card_a = all_cards[0]
    if not card_b and len(all_cards) > 1:
        card_b = all_cards[1]
    elif not card_b:
        card_b = card_a

    score_diff = card_a["sustainability_score"] - card_b["sustainability_score"]
    emiss_diff = card_a["total_emissions_tonnes"] - card_b["total_emissions_tonnes"]

    if score_diff > 0:
        winner = card_a["supplier_name"]
        pts = score_diff
    else:
        winner = card_b["supplier_name"]
        pts = abs(score_diff)

    summary = (
        f"🏆 **{winner}** leads with a sustainability index +{pts:.1f} pts higher. "
        f"**{card_a['supplier_name']}** accounts for {card_a['total_emissions_tonnes']:,.1f} t CO2e ({card_a['portfolio_share_pct']}% of portfolio) "
        f"vs **{card_b['supplier_name']}** at {card_b['total_emissions_tonnes']:,.1f} t CO2e ({card_b['portfolio_share_pct']}% of portfolio)."
    )

    class ComparisonResult(dict):
        """Dict that also supports indexing by int and iteration for backwards compatibility."""
        def __getitem__(self, key):
            if isinstance(key, int):
                return [self["supplier_a"], self["supplier_b"]][key]
            return super().__getitem__(key)
        def __iter__(self):
            return iter([self["supplier_a"], self["supplier_b"]])
        def __len__(self):
            return 2

    return ComparisonResult({
        "supplier_a": card_a,
        "supplier_b": card_b,
        "comparison_summary": summary,
        "score_diff": score_diff,
        "emissions_diff_tonnes": emiss_diff,
    })


if __name__ == "__main__":
    print("=" * 60)
    print("  SUPPLIER SUSTAINABILITY INTELLIGENCE SCORECARDS")
    print("=" * 60)
    cards = get_supplier_scorecards()
    for c in cards[:4]:
        status_flag = "⚠️ HIGH EMITTER" if c["is_high_emitter"] else "✓ SUSTAINABLE"
        print(f"[{c['sustainability_rating']}] {c['supplier_name']} ({c['country']}) — {status_flag}")
        print(f"  Score: {c['sustainability_score']}/100 | Total Emissions: {c['total_emissions_tonnes']:,} tonnes ({c['portfolio_share_pct']}%)")
        print(f"  Air Share: {c['air_share_pct']}% | Data Completeness: {c['data_completeness_pct']}%")
        print(f"  Action: {c['recommendations'][0]}\n")
