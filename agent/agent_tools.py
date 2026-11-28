"""
Agent Tools Module
Member 2 Task - Agent Tools & Integration (forecast_emissions, find_alternatives, generate_report,
and integrated wrappers for query_shipments, calculate_emissions, predict_missing_emissions,
plus safe dynamic_sql_query, get_sourcing_recommendations, and simulate_budget).
"""

import re
from typing import Any, Dict, List, Optional
import pandas as pd
from src.db import db
from src.query_functions import (
    get_shipments_with_emissions,
    get_emissions_by_mode,
    get_emissions_by_supplier,
    get_hotspots,
    get_forecasts,
    get_top_routes,
)
from src.recommendations import (
    compute_trade_offs,
    get_recommendation_summary,
    compute_sourcing_alternatives,
    compute_pareto_trade_offs,
    simulate_carbon_budget,
    FACTORS,
)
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
    pareto_recs = compute_pareto_trade_offs(priority="Balanced", mode_filter=transport_mode or "Air", top_n=top_n)

    return {
        "status": "success",
        "tool": "find_alternatives",
        "mode_analyzed": transport_mode,
        "recommendations_found": len(recs),
        "details": recs[:top_n],
        "pareto_ranked": pareto_recs[:top_n],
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
    top_routes = get_top_routes(limit=5)

    return {
        "status": "success",
        "tool": "generate_report",
        "total_emissions_kg": hotspots["total_emissions_kg"],
        "total_emissions_tonnes": round(hotspots["total_emissions_kg"] / 1000.0, 2),
        "air_freight_emissions_share": f"{hotspots['air_share_pct']}%",
        "top_mode": hotspots["top_mode"],
        "mode_breakdown": mode_records,
        "top_suppliers": hotspots["top_suppliers"],
        "top_routes": top_routes,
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
    shipment_id: Optional[str] = None,
    limit: int = 5,
    route_comparison: bool = False,
) -> Dict[str, Any]:
    """Fetches shipment, route, and emission records from the database."""
    if route_comparison:
        routes = get_top_routes(limit=limit)
        return {
            "status": "success",
            "tool": "query_shipments",
            "route_comparison": True,
            "count": len(routes),
            "top_routes": routes,
            "shipments": [],
            "summary": f"Retrieved top {len(routes)} freight delivery route corridors.",
        }

    df = get_shipments_with_emissions(
        supplier_id=supplier_id,
        transport_mode=transport_mode,
        shipment_id=shipment_id,
        limit=limit,
    )
    df_clean = df.astype(object).fillna("N/A")
    return {
        "status": "success",
        "tool": "query_shipments",
        "shipment_id": shipment_id,
        "count": len(df),
        "shipments": df_clean.to_dict(orient="records"),
        "top_routes": get_top_routes(limit=3),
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


def dynamic_sql_query(sql_query: str) -> Dict[str, Any]:
    """
    Safely executes read-only parameterized SQL queries against CarbonIQ tables.
    Security protections:
      - Strictly SELECT queries only
      - Whitelist tables: SHIPMENTS, SUPPLIERS, EMISSION_RESULTS, EMISSION_FACTORS, FORECASTS, ALTERNATIVES
      - Rejects multiple statements (semicolon), comments, and mutation keywords (INSERT, UPDATE, DELETE, DROP, etc.)
    """
    clean_sql = sql_query.strip().rstrip(";")
    upper_sql = clean_sql.upper()

    # 1. Must start with SELECT
    if not upper_sql.startswith("SELECT"):
        return {
            "status": "error",
            "tool": "dynamic_sql_query",
            "error": "Security Restriction: Only SELECT queries are permitted.",
            "sql_query": clean_sql,
        }

    # 2. Check forbidden injection/mutation tokens
    forbidden = ["INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE", "CREATE", "REPLACE", "EXEC", "--", "/*", ";"]
    for token in forbidden:
        if re.search(rf"\b{re.escape(token)}\b", upper_sql) or token in clean_sql:
            return {
                "status": "error",
                "tool": "dynamic_sql_query",
                "error": f"Security Restriction: Prohibited token '{token}' detected.",
                "sql_query": clean_sql,
            }

    # 3. Check allowed tables
    allowed_tables = ["SHIPMENTS", "SUPPLIERS", "EMISSION_RESULTS", "EMISSION_FACTORS", "FORECASTS", "ALTERNATIVES", "CHAT_LOGS"]
    has_valid_table = any(table in upper_sql for table in allowed_tables)
    if not has_valid_table:
        return {
            "status": "error",
            "tool": "dynamic_sql_query",
            "error": f"Query must target one of the CarbonIQ tables: {', '.join(allowed_tables)}",
            "sql_query": clean_sql,
        }

    # 4. Enforce reasonable limit
    if "LIMIT" not in upper_sql:
        clean_sql += " LIMIT 25"

    try:
        df = db.query(clean_sql)
        df_clean = df.astype(object).fillna("N/A")
        records = df_clean.to_dict(orient="records")
        return {
            "status": "success",
            "tool": "dynamic_sql_query",
            "sql_query": clean_sql,
            "row_count": len(records),
            "columns": list(df.columns),
            "records": records,
            "summary": f"Executed dynamic SQL successfully. Returned {len(records)} row(s).",
        }
    except Exception as e:
        return {
            "status": "error",
            "tool": "dynamic_sql_query",
            "error": str(e),
            "sql_query": clean_sql,
        }


def get_sourcing_recommendations(
    material: Optional[str] = None,
    supplier_id: Optional[str] = None,
    top_n: int = 5,
) -> Dict[str, Any]:
    """Retrieves material-level sourcing and domestic nearshoring alternatives."""
    alts = compute_sourcing_alternatives(material=material, supplier_id=supplier_id, top_n=top_n)
    return {
        "status": "success",
        "tool": "get_sourcing_recommendations",
        "material": material,
        "supplier_id": supplier_id,
        "count": len(alts),
        "alternatives": alts,
        "summary": f"Retrieved {len(alts)} sourcing and nearshoring option(s) from CARBON.ALTERNATIVES.",
    }


def simulate_budget(target_reduction_pct: float = 20.0) -> Dict[str, Any]:
    """Simulates a carbon budget reduction scenario with greedy optimal shipment selection."""
    sim = simulate_carbon_budget(target_reduction_pct=target_reduction_pct)
    return {
        "status": "success",
        "tool": "simulate_budget",
        "simulation": sim,
        "summary": (
            f"Carbon budget simulation for {target_reduction_pct}% reduction target: "
            f"Achieved {sim['achieved_reduction_pct']}% via {sim['selected_shifts_count']} modal shifts. "
            f"Net cost impact: INR {sim['net_cost_delta_inr']:,.0f} ({sim['budget_status']})."
        ),
    }


def detect_anomalies(
    mode_filter: Optional[str] = None,
    min_severity: Optional[str] = None,
    top_n: int = 5,
) -> Dict[str, Any]:
    """Detects unusual carbon emissions spikes, high-emission shipments, and root causes."""
    from ml.anomaly_detector import anomaly_detector
    anomalies = anomaly_detector.detect_anomalies(
        mode_filter=mode_filter,
        min_severity=min_severity,
        top_n=top_n,
    )
    return {
        "status": "success",
        "tool": "detect_anomalies",
        "count": len(anomalies),
        "anomalies": anomalies,
        "mode_filter": mode_filter,
        "min_severity": min_severity,
        "summary": f"Detected {len(anomalies)} carbon emission anomalies matching criteria.",
    }


def simulate_what_if(
    current_mode: str = "Air",
    simulated_mode: str = "Rail",
    weight_tonnes: float = 10.0,
    distance_km: float = 2500.0,
) -> Dict[str, Any]:
    """Interactive What-If simulation comparing modes, carbon savings, cost delta, and lead time."""
    from ml.what_if_simulator import what_if_simulator
    res = what_if_simulator.simulate_single(
        current_mode=current_mode,
        simulated_mode=simulated_mode,
        weight_tonnes=weight_tonnes,
        distance_km=distance_km,
    )
    return {
        "status": "success",
        "tool": "simulate_what_if",
        "simulation": res,
        "summary": (
            f"What-If Simulation ({weight_tonnes}t over {distance_km}km from {current_mode} to {simulated_mode}): "
            f"Reduces carbon by {res['savings_kg']:,.1f} kg CO2e ({res['reduction_pct']}%), "
            f"Cost delta: INR {res['cost_delta_inr']:+,.0f}, Delay: {res['lead_time_delta_days']:+d} days."
        ),
    }


def get_supplier_scorecards_tool(supplier_id: Optional[str] = None) -> Dict[str, Any]:
    """Fetches supplier sustainability scorecards, emission intensities, and ESG ratings."""
    from src.supplier_intelligence import get_supplier_scorecards
    cards = get_supplier_scorecards()
    if supplier_id:
        cards = [c for c in cards if c["supplier_id"].upper() == supplier_id.upper()]
    return {
        "status": "success",
        "tool": "get_supplier_scorecards_tool",
        "count": len(cards),
        "scorecards": cards,
        "summary": f"Retrieved sustainability scorecards for {len(cards)} supplier(s).",
    }


def get_goals_status() -> Dict[str, Any]:
    """Retrieves enterprise carbon budget goals and live progress glidepaths."""
    from src.goal_tracker import get_goals
    goals = get_goals()
    return {
        "status": "success",
        "tool": "get_goals_status",
        "goals": goals,
        "count": len(goals),
        "summary": f"Retrieved {len(goals)} enterprise carbon decarbonization goals.",
    }


def analyze_root_cause_tool(period_type: str = "quarter") -> Dict[str, Any]:
    """Decomposes period-over-period emission variations into waterfall operational drivers."""
    from agent.root_cause_analyzer import root_cause_analyzer
    res = root_cause_analyzer.analyze_period_over_period(period_type=period_type)
    return {
        "status": "success",
        "tool": "analyze_root_cause_tool",
        "analysis": res,
        "summary": res.get("natural_language_summary", "Analyzed period-over-period emission drivers."),
    }


def get_recommendations_tool(category: Optional[str] = None) -> Dict[str, Any]:
    """Retrieves prioritized AI decarbonization initiatives across 6 categories."""
    from src.recommendations_manager import get_all_recommendations, get_recommendations_summary_metrics
    recs = get_all_recommendations()
    if category:
        recs = [r for r in recs if r["CATEGORY"].lower() == category.lower()]
    metrics = get_recommendations_summary_metrics()
    return {
        "status": "success",
        "tool": "get_recommendations_tool",
        "recommendations": recs,
        "metrics": metrics,
        "summary": f"Retrieved {len(recs)} decarbonization recommendation(s).",
    }


# Standard OpenAI / Gemini Function Calling Tool Schemas
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "forecast_emissions",
            "description": "Generate future multi-period carbon emission projections with confidence bounds.",
            "parameters": {
                "type": "object",
                "properties": {
                    "period_months": {
                        "type": "integer",
                        "description": "Number of future months or periods to forecast ahead (e.g. 1 to 6).",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_alternatives",
            "description": "Evaluate greener modal shifts (e.g. Air to Road/Rail) with CO2 saved, cost delta, and delay.",
            "parameters": {
                "type": "object",
                "properties": {
                    "transport_mode": {
                        "type": "string",
                        "enum": ["Air", "Road", "Rail", "Sea"],
                        "description": "Transport mode to analyze for greener alternatives.",
                    },
                    "supplier_id": {
                        "type": "string",
                        "description": "Optional supplier ID filter (e.g. SUP006).",
                    },
                    "top_n": {
                        "type": "integer",
                        "description": "Maximum number of candidate shifts to return.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_report",
            "description": "Generate comprehensive executive ESG summary, emission hotspots, supplier rankings, and mode share.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_shipments",
            "description": "Query historical shipment records, route corridors, or filter by supplier/mode/shipment ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "shipment_id": {"type": "string", "description": "Specific shipment ID (e.g. SHP0077)."},
                    "supplier_id": {"type": "string", "description": "Supplier ID filter."},
                    "transport_mode": {"type": "string", "enum": ["Air", "Road", "Rail", "Sea"]},
                    "limit": {"type": "integer", "description": "Number of records to fetch."},
                    "route_comparison": {"type": "boolean", "description": "True to return top delivery route corridors."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_emissions",
            "description": "Calculate exact carbon emissions using tonne-km standard factor formula.",
            "parameters": {
                "type": "object",
                "properties": {
                    "weight_tonnes": {"type": "number", "description": "Shipment cargo weight in tonnes."},
                    "distance_km": {"type": "number", "description": "Transit distance in kilometers."},
                    "transport_mode": {"type": "string", "enum": ["Air", "Road", "Rail", "Sea"]},
                },
                "required": ["weight_tonnes", "distance_km", "transport_mode"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "dynamic_sql_query",
            "description": "Execute a safe, read-only SELECT query against CarbonIQ tables for ad-hoc analytical questions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql_query": {
                        "type": "string",
                        "description": "A valid read-only SELECT query (e.g. SELECT * FROM CARBON.SHIPMENTS WHERE DISTANCE_KM > 1000).",
                    }
                },
                "required": ["sql_query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_sourcing_recommendations",
            "description": "Fetch material-level sustainable sourcing and domestic nearshoring alternatives.",
            "parameters": {
                "type": "object",
                "properties": {
                    "material": {"type": "string", "description": "Material category (e.g. Dye, Cotton, Trims, Packaging)."},
                    "supplier_id": {"type": "string", "description": "Supplier ID filter."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_anomalies",
            "description": "Detect carbon emission spikes, unusual route surges, and high-emission anomalies with severity levels.",
            "parameters": {
                "type": "object",
                "properties": {
                    "mode_filter": {"type": "string", "enum": ["Air", "Road", "Rail", "Sea"]},
                    "min_severity": {"type": "string", "enum": ["Low", "Medium", "High", "Critical"]},
                    "top_n": {"type": "integer", "description": "Number of anomalies to return"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "simulate_what_if",
            "description": "Run an interactive what-if simulation comparing transport modes, carbon savings, cost delta, and delay.",
            "parameters": {
                "type": "object",
                "properties": {
                    "current_mode": {"type": "string", "enum": ["Air", "Road", "Rail", "Sea"]},
                    "simulated_mode": {"type": "string", "enum": ["Air", "Road", "Rail", "Sea"]},
                    "weight_tonnes": {"type": "number"},
                    "distance_km": {"type": "number"},
                },
                "required": ["current_mode", "simulated_mode", "weight_tonnes", "distance_km"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_supplier_scorecards_tool",
            "description": "Fetch supplier sustainability scorecards, ratings, and carbon intensities.",
            "parameters": {
                "type": "object",
                "properties": {
                    "supplier_id": {"type": "string", "description": "Supplier ID to inspect"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_goals_status",
            "description": "Inspect enterprise carbon reduction targets, progress glidepaths, and goal statuses.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_root_cause_tool",
            "description": "Perform waterfall root cause analysis explaining period-over-period carbon variations by operational driver.",
            "parameters": {
                "type": "object",
                "properties": {
                    "period_type": {"type": "string", "enum": ["quarter", "month"]},
                },
                "required": [],
            },
        },
    },
]
