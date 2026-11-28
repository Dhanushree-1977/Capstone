"""
Intelligent Notification and Alert Center Module
Manages real-time emission alerts, budget threshold breaches, supplier deterioration,
and critical anomalies stored in CARBON.ALERTS.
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


def get_alerts(
    severity: Optional[str] = None,
    status: Optional[str] = None,
    status_filter: Optional[str] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """Fetches alerts from CARBON.ALERTS with optional filtering."""
    eff_status = status_filter if status_filter is not None else status
    sql = "SELECT * FROM CARBON.ALERTS WHERE 1=1"
    params = []
    if severity and severity != "All":
        sql += " AND UPPER(SEVERITY) = UPPER(?)"
        params.append(severity)
    if eff_status and eff_status != "All":
        sql += " AND UPPER(STATUS) = UPPER(?)"
        params.append(eff_status)

    sql += f" ORDER BY CASE SEVERITY WHEN 'Critical' THEN 1 WHEN 'High' THEN 2 WHEN 'Medium' THEN 3 ELSE 4 END, CREATED_AT DESC LIMIT {limit}"
    df = db.query(sql, tuple(params) if params else None)
    if df.empty:
        return []

    records = []
    for raw in df.to_dict(orient="records"):
        # Normalize keys so both uppercase and lowercase, plus aliases work seamlessly
        r = {k.lower(): v for k, v in raw.items()}
        r.update({k.upper(): v for k, v in raw.items()})
        # Add friendly aliases
        r["alert_id"] = raw.get("ALERT_ID") or raw.get("alert_id")
        r["title"] = raw.get("TITLE") or raw.get("title") or ""
        r["message"] = raw.get("DESCRIPTION") or raw.get("description") or raw.get("message") or ""
        r["description"] = r["message"]
        r["severity"] = raw.get("SEVERITY") or raw.get("severity") or "Medium"
        r["category"] = raw.get("ALERT_TYPE") or raw.get("alert_type") or raw.get("category") or "GENERAL"
        r["alert_type"] = r["category"]
        r["created_at"] = raw.get("CREATED_AT") or raw.get("created_at") or ""
        r["status"] = raw.get("STATUS") or raw.get("status") or "UNREAD"
        r["suggested_action"] = raw.get("SUGGESTED_ACTION") or raw.get("suggested_action") or ""
        records.append(r)

    return records


def get_unread_count() -> int:
    """Returns number of unread alerts."""
    df = db.query("SELECT COUNT(*) AS CNT FROM CARBON.ALERTS WHERE UPPER(STATUS) = 'UNREAD'")
    if df.empty:
        return 0
    return int(df.iloc[0]["CNT"])


def mark_alert_status(alert_id: int, new_status: str):
    """Updates status of an alert (e.g. READ, DISMISSED, UNREAD)."""
    db.execute(
        "UPDATE CARBON.ALERTS SET STATUS = ? WHERE ALERT_ID = ?",
        (new_status.upper(), alert_id),
    )


def create_alert(
    alert_type: str,
    severity: str,
    title: str,
    description: str,
    suggested_action: str,
    related_entity_type: str = "SYSTEM",
    related_entity_id: str = "GENERAL",
) -> int:
    """Inserts a new alert into CARBON.ALERTS."""
    now_str = datetime.now().isoformat()
    return db.execute(
        """
        INSERT INTO CARBON.ALERTS
        (ALERT_TYPE, SEVERITY, TITLE, DESCRIPTION, SUGGESTED_ACTION, RELATED_ENTITY_TYPE, RELATED_ENTITY_ID, STATUS, CREATED_AT)
        VALUES (?, ?, ?, ?, ?, ?, ?, 'UNREAD', ?)
        """,
        (alert_type, severity, title, description, suggested_action, related_entity_type, related_entity_id, now_str),
    )


def clear_all_alerts():
    """Clears all dismissed alerts or marks all as read."""
    db.execute("UPDATE CARBON.ALERTS SET STATUS = 'READ' WHERE STATUS = 'UNREAD'")


if __name__ == "__main__":
    print("=" * 60)
    print("  ALERT MANAGEMENT CENTER")
    print("=" * 60)
    unread = get_unread_count()
    print(f"Unread Alerts: {unread}")
    alerts = get_alerts()
    for a in alerts[:3]:
        print(f"[{a['SEVERITY'].upper()}] {a['TITLE']}")
        print(f"  Description: {a['DESCRIPTION']}")
        print(f"  Action     : {a['SUGGESTED_ACTION']}\n")
