"""
Agent Tools Module
Member 2 Task - Agent Tools & Integration (forecast_emissions, find_alternatives, generate_report,
and integrated wrappers for query_shipments, calculate_emissions, predict_missing_emissions)
"""

from typing import Any, Dict, List, Optional
import pandas as pd
from src.db import db
from src.query_functions import (
    get_shipments_with_emissions,
    get_emissions_by_mode,
    get_emissions_by_supplier,
    get_hotspots,
    get_forecasts,
)
from src.recommendations import compute_trade_offs, get_recommendation_summary, FACTORS
from ml.forecaster import generate_future_forecasts, MODEL_VERSION
from ml.estimator import estimator


def forecast_emissions(period_months: int = 3) -> Dict[str, Any]:
    """Generates future emission projections with lower and upper confidence bounds."""
    df_fc = generate_future_forecasts(periods=period_months, save_to_db=True)
    total_projected = df_fc["PREDICTED_KG"].sum()
    first_month = df_fc.iloc[0]

    return {
        "status": "success",
        "tool": "forecast_emissions",
        "period_months": period_months,
        "total_projected_kg": round(float(total_projected), 2),
        "total_projected_tonnes": round(float(total_projected / 1000.0), 2),
        "monthly_breakdown": df_fc.to_dict(orient="records"),
        "model_version": MODEL_VERSION,
        "summary": (
            f"Over the next {period_months} months, total projected emissions are "
            f"{total_projected / 1000.0:,.1f} tonnes CO2e. First period projection is "
            f"{first_month['PREDICTED_KG']:,.1f} kg (range: {first_month['LOWER_KG']:,.1f} to "
            f"{first_month['UPPER_KG']:,.1f} kg CO2e)."
        ),
    }


def find_alternatives(
    supplier_id: Optional[str] = None,
    transport_mode: Optional[str] = "Air",
    top_n: int = 5,
) -> Dict[str, Any]:
    """
    Finds greener alternative transport modes or suppliers for carbon-heavy shipments.
    Computes trade-offs in CO2 saved, cost delta (INR), and lead time delay (days).
    """
    recs = compute_trade_offs(mode_filter=transport_mode, top_n=top_n)
    summary_data = get_recommendation_summary()

    return {
        "status": "success",
        "tool": "find_alternatives",
        "mode_analyzed": transport_mode,
        "recommendations_found": len(recs),
        "details": recs[:top_n],
        "portfolio_summary": summary_data,
        "summary": (
            f"Analyzed high-emission {transport_mode} shipments. Found {len(recs)} viable modal shifts. "
            f"Full adoption across {summary_data['candidate_shipments_count']} shipments can save "
            f"{summary_data['total_co2_saved_tonnes']} tonnes CO2e ({summary_data['avg_reduction_pct']}% reduction), "
            f"with an average delay of +{summary_data['avg_delay_days']} days."
        ),
    }


def generate_report() -> Dict[str, Any]:
    """Generates an executive summary of carbon emissions, hotspots, and recommendations."""
    hotspots = get_hotspots(top_n=5)
    recs_summary = get_recommendation_summary()
    forecast_data = forecast_emissions(period_months=3)
    df_mode = get_emissions_by_mode()
    mode_records = df_mode.to_dict(orient="records") if not df_mode.empty else []

    # Monthly breakdown for period-specific queries
    sql_monthly = """
        SELECT
            SUBSTR(S.SHIPMENT_DATE, 1, 7) AS MONTH_YEAR,
            COUNT(*) AS SHIPMENTS_COUNT,
            ROUND(SUM(R.TOTAL_EMISSIONS_KG), 2) AS TOTAL_EMISSIONS_KG
        FROM CARBON.SHIPMENTS S
        JOIN CARBON.EMISSION_RESULTS R ON S.SHIPMENT_ID = R.SHIPMENT_ID
        WHERE S.SHIPMENT_DATE IS NOT NULL
        GROUP BY SUBSTR(S.SHIPMENT_DATE, 1, 7)
        ORDER BY MONTH_YEAR DESC
    """
    df_monthly = db.query(sql_monthly)
    monthly_records = df_monthly.to_dict(orient="records") if not df_monthly.empty else []
    latest_month = monthly_records[0] if monthly_records else {}
    prev_month = monthly_records[1] if len(monthly_records) > 1 else {}

    return {
        "status": "success",
        "tool": "generate_report",
        "total_emissions_kg": hotspots["total_emissions_kg"],
        "total_emissions_tonnes": round(hotspots["total_emissions_kg"] / 1000.0, 2),
        "air_freight_emissions_share": f"{hotspots['air_share_pct']}%",
        "top_mode": hotspots["top_mode"],
        "mode_breakdown": mode_records,
        "top_suppliers": hotspots["top_suppliers"],
        "latest_month": latest_month,
        "previous_month": prev_month,
        "monthly_records": monthly_records,
        "reduction_potential_tonnes": recs_summary["total_co2_saved_tonnes"],
        "reduction_potential_pct": f"{recs_summary['avg_reduction_pct']}%",
        "next_quarter_forecast_tonnes": forecast_data["total_projected_tonnes"],
        "summary": (
            f"EXECUTIVE CARBON REPORT:\n"
            f"- Total Recorded Emissions: {hotspots['total_emissions_kg'] / 1000.0:,.1f} tonnes CO2e.\n"
            f"- Air freight accounts for {hotspots['air_share_pct']}% of transport emissions.\n"
            f"- Switching top air shipments to road/rail can save {recs_summary['total_co2_saved_tonnes']} tonnes CO2e "
            f"({recs_summary['avg_reduction_pct']}% cut).\n"
            f"- Projected emissions for the upcoming quarter: {forecast_data['total_projected_tonnes']} tonnes CO2e."
        ),
    }


def query_shipments(
    supplier_id: Optional[str] = None,
    transport_mode: Optional[str] = None,
    limit: int = 5,
) -> Dict[str, Any]:
    """Fetches shipment and emission records from the database."""
    df = get_shipments_with_emissions(supplier_id=supplier_id, transport_mode=transport_mode, limit=limit)
    df_clean = df.fillna("N/A")
    return {
        "status": "success",
        "tool": "query_shipments",
        "count": len(df),
        "shipments": df_clean.to_dict(orient="records"),
        "summary": f"Retrieved {len(df)} shipments matching query filters.",
    }


def calculate_emissions(
    weight_tonnes: float,
    distance_km: float,
    transport_mode: str,
) -> Dict[str, Any]:
    """Computes exact transport emissions using standard factor multiplication."""
    factor = FACTORS.get(transport_mode, 0.10)
    emissions_kg = round(weight_tonnes * distance_km * factor, 4)
    return {
        "status": "success",
        "tool": "calculate_emissions",
        "weight_tonnes": weight_tonnes,
        "distance_km": distance_km,
        "transport_mode": transport_mode,
        "emission_factor_kg_tonne_km": factor,
        "total_emissions_kg": emissions_kg,
        "summary": (
            f"A {weight_tonnes} tonne shipment over {distance_km} km via {transport_mode} "
            f"generates {emissions_kg:,.2f} kg CO2e (factor: {factor} kg CO2e/tonne-km)."
        ),
    }


def predict_missing_emissions(shipment_data: Dict[str, Any]) -> Dict[str, Any]:
    """Uses ML estimator to gap-fill missing distance or weight and compute emissions."""
    predicted_kg = estimator.predict_missing(shipment_data)
    return {
        "status": "success",
        "tool": "predict_missing_emissions",
        "input_data": shipment_data,
        "estimated_emissions_kg": predicted_kg,
        "method": "RandomForest ML Gap-Filling Estimator",
        "summary": (
            f"ML model estimated {predicted_kg:,.2f} kg CO2e for shipment "
            f"{shipment_data.get('SHIPMENT_ID', 'N/A')} with incomplete logistics attributes."
        ),
    }
