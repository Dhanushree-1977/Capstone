"""
AI Recommendation Engine and Action Tracker Module
Manages multi-category supply chain decarbonization strategies:
  - Transportation
  - Supplier Selection
  - Logistics & Routing
  - Energy Efficiency
  - Packaging & Volumetric Weight
  - Supply Chain Operations
Tracks implementation status: Pending, In Progress, Completed in CARBON.RECOMMENDATIONS_STATE.
"""

import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.db import db


def get_all_recommendations(category_filter: Optional[str] = None, status_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    """Fetches recommendations from CARBON.RECOMMENDATIONS_STATE with optional filtering."""
    sql = "SELECT * FROM CARBON.RECOMMENDATIONS_STATE WHERE 1=1"
    params = []
    if category_filter and category_filter != "All":
        sql += " AND UPPER(CATEGORY) = UPPER(?)"
        params.append(category_filter)
    if status_filter and status_filter != "All":
        sql += " AND UPPER(STATUS) = UPPER(?)"
        params.append(status_filter)

    sql += " ORDER BY IMPACT_KG DESC"
    df = db.query(sql, tuple(params) if params else None)
    if df.empty:
        return []
    return df.to_dict(orient="records")


def update_recommendation_status(rec_id: str, new_status: str):
    """Updates the implementation status (Pending, In Progress, Completed)."""
    now_str = datetime.now().isoformat()
    db.execute(
        "UPDATE CARBON.RECOMMENDATIONS_STATE SET STATUS = ?, UPDATED_AT = ? WHERE REC_ID = ?",
        (new_status, now_str, rec_id),
    )


def get_recommendations_summary_metrics() -> Dict[str, Any]:
    """Computes summary metrics for recommendations."""
    df = db.query("SELECT * FROM CARBON.RECOMMENDATIONS_STATE")
    if df.empty:
        return {
            "total_count": 0,
            "total_impact_tonnes": 0.0,
            "total_potential_savings_tonnes": 0.0,
            "net_cost_impact_inr": 0.0,
            "total_roi_inr": 0.0,
            "completed_count": 0,
            "in_progress_count": 0,
            "pending_count": 0,
            "status_breakdown": {"Completed": 0, "In Progress": 0, "Pending": 0},
        }

    tot_kg = df["IMPACT_KG"].sum()
    tot_cost = df["COST_IMPACT_INR"].sum()
    completed = int((df["STATUS"] == "Completed").sum())
    in_prog = int((df["STATUS"] == "In Progress").sum())
    pending = int((df["STATUS"] == "Pending").sum())

    total_tonnes = round(tot_kg / 1000.0, 1)
    return {
        "total_count": len(df),
        "total_impact_tonnes": total_tonnes,
        "total_potential_savings_tonnes": total_tonnes,
        "net_cost_impact_inr": round(float(tot_cost), 2),
        "total_roi_inr": round(float(tot_cost), 2),
        "completed_count": completed,
        "in_progress_count": in_prog,
        "pending_count": pending,
        "status_breakdown": {
            "Completed": completed,
            "In Progress": in_prog,
            "Pending": pending,
        },
    }


if __name__ == "__main__":
    print("=" * 60)
    print("  AI DECARBONIZATION RECOMMENDATIONS")
    print("=" * 60)
    recs = get_all_recommendations()
    metrics = get_recommendations_summary_metrics()
    print(f"Total Recommendations: {metrics['total_count']} | Potential Impact: {metrics['total_impact_tonnes']} tonnes CO2e")
    print(f"Status: {metrics['completed_count']} Completed | {metrics['in_progress_count']} In Progress | {metrics['pending_count']} Pending\n")
    for r in recs:
        print(f"[{r['STATUS'].upper()}] ({r['CATEGORY']}) {r['TITLE']}")
        print(f"  Impact: {r['IMPACT_KG'] / 1000.0:,.1f} tonnes CO2e | Feasibility: {r['FEASIBILITY']}")
        print(f"  Rationale: {r['STRATEGY_RATIONALE']}\n")
