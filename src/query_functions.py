"""
Query Functions for Carbon Footprint Tracker
Member 2 Task - SAP HANA Cloud Query and Aggregation Layer
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
import pandas as pd
from src.db import db


def get_shipments_with_emissions(
    supplier_id: Optional[str] = None,
    transport_mode: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    shipment_id: Optional[str] = None,
    limit: int = 500,
) -> pd.DataFrame:
    """Fetch shipments joined with supplier and emission results."""
    sql = """
        SELECT
            S.SHIPMENT_ID,
            S.SHIPMENT_DATE,
            S.SUPPLIER_ID,
            SUP.SUPPLIER_NAME,
            SUP.COUNTRY,
            SUP.SUSTAINABILITY_RATING,
            S.ORIGIN,
            S.DESTINATION,
            S.TRANSPORT_MODE,
            S.DISTANCE_KM,
            S.WEIGHT_TONNES,
            S.FUEL_LITRES,
            R.TOTAL_EMISSIONS_KG,
            R.EMISSIONS_PER_TONNE_KM,
            R.CALCULATION_METHOD
        FROM CARBON.SHIPMENTS S
        LEFT JOIN CARBON.SUPPLIERS SUP
          ON S.SUPPLIER_ID = SUP.SUPPLIER_ID
        LEFT JOIN CARBON.EMISSION_RESULTS R
          ON S.SHIPMENT_ID = R.SHIPMENT_ID
        WHERE 1=1
    """
    params = []
    if shipment_id:
        sql += " AND UPPER(S.SHIPMENT_ID) = UPPER(?)"
        params.append(shipment_id.strip())
    if supplier_id:
        sql += " AND S.SUPPLIER_ID = ?"
        params.append(supplier_id)
    if transport_mode:
        sql += " AND UPPER(S.TRANSPORT_MODE) = UPPER(?)"
        params.append(transport_mode)
    if start_date:
        sql += " AND S.SHIPMENT_DATE >= ?"
        params.append(start_date)
    if end_date:
        sql += " AND S.SHIPMENT_DATE <= ?"
        params.append(end_date)

    sql += f" ORDER BY S.SHIPMENT_DATE DESC LIMIT {limit}"
    return db.query(sql, tuple(params) if params else None)


def get_emissions_by_mode() -> pd.DataFrame:
    """Aggregates emissions, tonnage, and shipment counts by transport mode."""
    sql = """
        SELECT
            S.TRANSPORT_MODE,
            COUNT(S.SHIPMENT_ID) AS SHIPMENT_COUNT,
            ROUND(SUM(S.WEIGHT_TONNES), 2) AS TOTAL_WEIGHT_TONNES,
            ROUND(SUM(R.TOTAL_EMISSIONS_KG), 2) AS TOTAL_EMISSIONS_KG,
            ROUND(AVG(R.TOTAL_EMISSIONS_KG), 2) AS AVG_EMISSIONS_PER_SHIPMENT,
            ROUND(AVG(R.EMISSIONS_PER_TONNE_KM), 4) AS AVG_EMISSION_FACTOR
        FROM CARBON.SHIPMENTS S
        JOIN CARBON.EMISSION_RESULTS R
          ON S.SHIPMENT_ID = R.SHIPMENT_ID
        WHERE S.TRANSPORT_MODE IS NOT NULL
        GROUP BY S.TRANSPORT_MODE
        ORDER BY TOTAL_EMISSIONS_KG DESC
    """
    return db.query(sql)


def get_emissions_by_supplier() -> pd.DataFrame:
    """Aggregates emissions and sustainability ratings by supplier."""
    sql = """
        SELECT
            SUP.SUPPLIER_ID,
            SUP.SUPPLIER_NAME,
            SUP.COUNTRY,
            SUP.SUSTAINABILITY_RATING,
            COUNT(S.SHIPMENT_ID) AS SHIPMENT_COUNT,
            ROUND(SUM(R.TOTAL_EMISSIONS_KG), 2) AS TOTAL_EMISSIONS_KG,
            ROUND(AVG(R.TOTAL_EMISSIONS_KG), 2) AS AVG_EMISSIONS_KG
        FROM CARBON.SUPPLIERS SUP
        JOIN CARBON.SHIPMENTS S
          ON SUP.SUPPLIER_ID = S.SUPPLIER_ID
        JOIN CARBON.EMISSION_RESULTS R
          ON S.SHIPMENT_ID = R.SHIPMENT_ID
        GROUP BY SUP.SUPPLIER_ID, SUP.SUPPLIER_NAME, SUP.COUNTRY, SUP.SUSTAINABILITY_RATING
        ORDER BY TOTAL_EMISSIONS_KG DESC
    """
    return db.query(sql)


def get_hotspots(top_n: int = 5) -> Dict[str, Any]:
    """Identifies top carbon emission hotspots across modes, suppliers, and individual shipments."""
    by_mode = get_emissions_by_mode()
    by_supplier = get_emissions_by_supplier()

    top_shipments_sql = f"""
        SELECT
            S.SHIPMENT_ID,
            S.SUPPLIER_ID,
            S.ORIGIN,
            S.DESTINATION,
            S.TRANSPORT_MODE,
            S.WEIGHT_TONNES,
            S.DISTANCE_KM,
            R.TOTAL_EMISSIONS_KG
        FROM CARBON.SHIPMENTS S
        JOIN CARBON.EMISSION_RESULTS R
          ON S.SHIPMENT_ID = R.SHIPMENT_ID
        ORDER BY R.TOTAL_EMISSIONS_KG DESC
        LIMIT {top_n}
    """
    top_shipments = db.query(top_shipments_sql)

    total_emissions = by_mode["TOTAL_EMISSIONS_KG"].sum() if not by_mode.empty else 0
    air_emissions = (
        by_mode[by_mode["TRANSPORT_MODE"] == "Air"]["TOTAL_EMISSIONS_KG"].sum()
        if not by_mode.empty
        else 0
    )
    air_share_pct = (air_emissions / total_emissions * 100) if total_emissions > 0 else 0

    return {
        "total_emissions_kg": float(total_emissions),
        "top_mode": by_mode.iloc[0]["TRANSPORT_MODE"] if not by_mode.empty else "N/A",
        "air_share_pct": float(round(air_share_pct, 2)),
        "top_suppliers": by_supplier.head(top_n).to_dict(orient="records"),
        "top_shipments": top_shipments.to_dict(orient="records"),
        "mode_breakdown": by_mode.to_dict(orient="records"),
    }


def get_alternatives(
    material: Optional[str] = None,
    alt_mode: Optional[str] = None,
) -> pd.DataFrame:
    """Fetch alternative sourcing and transport options."""
    sql = "SELECT * FROM CARBON.ALTERNATIVES WHERE 1=1"
    params = []
    if material:
        sql += " AND UPPER(MATERIAL) LIKE UPPER(?)"
        params.append(f"%{material}%")
    if alt_mode:
        sql += " AND UPPER(ALT_MODE) = UPPER(?)"
        params.append(alt_mode)

    sql += " ORDER BY COST_INR ASC"
    return db.query(sql, tuple(params) if params else None)


def get_forecasts(limit: int = 20) -> pd.DataFrame:
    """Fetch stored forecast records."""
    sql = f"""
        SELECT
            FORECAST_ID,
            PERIOD_START,
            PREDICTED_KG,
            LOWER_KG,
            UPPER_KG,
            MODEL_VERSION,
            CREATED_AT
        FROM CARBON.FORECASTS
        ORDER BY PERIOD_START ASC
        LIMIT {limit}
    """
    return db.query(sql)


def insert_forecast(
    period_start: str,
    predicted_kg: float,
    lower_kg: float,
    upper_kg: float,
    model_version: str = "v1.0-forecaster",
):
    """Inserts a single forecast prediction."""
    now_str = datetime.now().isoformat()
    sql = """
        INSERT INTO CARBON.FORECASTS
        (PERIOD_START, PREDICTED_KG, LOWER_KG, UPPER_KG, MODEL_VERSION, CREATED_AT)
        VALUES (?, ?, ?, ?, ?, ?)
    """
    return db.execute(sql, (period_start, predicted_kg, lower_kg, upper_kg, model_version, now_str))


def log_chat_interaction(
    question: str,
    tool_used: str,
    answer: str,
    response_ms: int,
    feedback: Optional[int] = None,
) -> int:
    """Logs user conversation, tool execution, and latency to CARBON.CHAT_LOGS."""
    now_str = datetime.now().isoformat()
    sql = """
        INSERT INTO CARBON.CHAT_LOGS
        (ASKED_AT, QUESTION, TOOL_USED, ANSWER, RESPONSE_MS, FEEDBACK)
        VALUES (?, ?, ?, ?, ?, ?)
    """
    return db.execute(sql, (now_str, question, tool_used, answer, response_ms, feedback))


def update_chat_feedback(log_id: int, feedback: int):
    """Updates user feedback (1 for thumbs up, -1 for thumbs down) for a chat response."""
    sql = "UPDATE CARBON.CHAT_LOGS SET FEEDBACK = ? WHERE LOG_ID = ?"
    db.execute(sql, (feedback, log_id))


def get_chat_logs(limit: int = 50) -> pd.DataFrame:
    """Retrieves recent chat logs and user ratings."""
    sql = f"""
        SELECT
            LOG_ID,
            ASKED_AT,
            QUESTION,
            TOOL_USED,
            ANSWER,
            RESPONSE_MS,
            FEEDBACK
        FROM CARBON.CHAT_LOGS
        ORDER BY LOG_ID DESC
        LIMIT {limit}
    """
    return db.query(sql)


def get_top_routes(limit: int = 5) -> List[Dict[str, Any]]:
    """Aggregates emissions, distance, and payload across top logistics delivery routes."""
    sql = f"""
        SELECT
            S.ORIGIN,
            S.DESTINATION,
            S.TRANSPORT_MODE,
            COUNT(*) AS SHIPMENT_COUNT,
            ROUND(SUM(R.TOTAL_EMISSIONS_KG), 2) AS TOTAL_EMISSIONS_KG,
            ROUND(AVG(S.DISTANCE_KM), 2) AS AVG_DISTANCE_KM,
            ROUND(AVG(S.WEIGHT_TONNES), 2) AS AVG_WEIGHT_TONNES
        FROM CARBON.SHIPMENTS S
        JOIN CARBON.EMISSION_RESULTS R ON S.SHIPMENT_ID = R.SHIPMENT_ID
        WHERE S.ORIGIN IS NOT NULL AND S.DESTINATION IS NOT NULL
        GROUP BY S.ORIGIN, S.DESTINATION, S.TRANSPORT_MODE
        ORDER BY TOTAL_EMISSIONS_KG DESC
        LIMIT {limit}
    """
    df = db.query(sql)
    return df.to_dict(orient="records") if not df.empty else []

