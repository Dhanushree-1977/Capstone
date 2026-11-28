"""
AI Carbon Anomaly Detection Module
Analyzes historical carbon emission records using multivariate Isolation Forest,
statistical Z-scores, and mode-corridor benchmarks to detect unusual emission spikes,
inefficiencies, and high-emission anomalies with root-cause explanations and severity tags.
"""

import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.db import db
from src.recommendations import FACTORS, MODE_BENCHMARKS


class CarbonAnomalyDetector:
    """
    Multivariate ML and Statistical Anomaly Detector for Supply Chain Emissions.
    Detects unusual surges, inefficient transport allocations, and supplier outliers.
    """

    def __init__(self, contamination: float = 0.08):
        self.contamination = contamination
        self.model = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100,
        )

    def detect_anomalies(
        self,
        mode_filter: Optional[str] = None,
        min_severity: Optional[str] = None,
        top_n: int = 20,
        sync_to_alerts: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Analyzes shipment emissions and flags anomalies with severity, root cause, and recommendations.
        """
        sql = """
            SELECT
                S.SHIPMENT_ID,
                S.SHIPMENT_DATE,
                S.SUPPLIER_ID,
                SUP.SUPPLIER_NAME,
                SUP.SUSTAINABILITY_RATING,
                S.ORIGIN,
                S.DESTINATION,
                S.TRANSPORT_MODE,
                S.DISTANCE_KM,
                S.WEIGHT_TONNES,
                R.TOTAL_EMISSIONS_KG,
                R.EMISSIONS_PER_TONNE_KM
            FROM CARBON.SHIPMENTS S
            JOIN CARBON.EMISSION_RESULTS R
              ON S.SHIPMENT_ID = R.SHIPMENT_ID
            LEFT JOIN CARBON.SUPPLIERS SUP
              ON S.SUPPLIER_ID = SUP.SUPPLIER_ID
            WHERE S.DISTANCE_KM IS NOT NULL
              AND S.WEIGHT_TONNES IS NOT NULL
              AND R.TOTAL_EMISSIONS_KG IS NOT NULL
        """
        df = db.query(sql)
        if df.empty or len(df) < 15:
            return []

        if mode_filter and mode_filter != "All":
            df = df[df["TRANSPORT_MODE"].str.upper() == mode_filter.upper()].copy()

        if df.empty:
            return []

        # 1. Statistical Baseline & Z-Scores
        mean_emissions = df["TOTAL_EMISSIONS_KG"].mean()
        std_emissions = df["TOTAL_EMISSIONS_KG"].std() or 1.0
        df["Z_SCORE"] = (df["TOTAL_EMISSIONS_KG"] - mean_emissions) / std_emissions

        # Expected baseline emissions for corridor and mode
        df["EXPECTED_EMISSIONS_KG"] = df.apply(
            lambda r: r["DISTANCE_KM"] * r["WEIGHT_TONNES"] * FACTORS.get(r["TRANSPORT_MODE"], 0.10),
            axis=1,
        )
        df["DEVIATION_RATIO"] = df["TOTAL_EMISSIONS_KG"] / np.where(df["EXPECTED_EMISSIONS_KG"] == 0, 1.0, df["EXPECTED_EMISSIONS_KG"])

        # 2. Multivariate Isolation Forest
        feature_cols = ["DISTANCE_KM", "WEIGHT_TONNES", "TOTAL_EMISSIONS_KG"]
        X = df[feature_cols].copy().fillna(0)
        self.model.fit(X)
        df["ISO_PRED"] = self.model.predict(X)  # -1 is anomaly, 1 is normal
        df["ISO_SCORE"] = self.model.decision_function(X)  # lower = more abnormal

        anomalies = []
        for _, row in df.iterrows():
            z = float(row["Z_SCORE"])
            iso_pred = int(row["ISO_PRED"])
            iso_score = float(row["ISO_SCORE"])
            tot_kg = float(row["TOTAL_EMISSIONS_KG"])
            dist = float(row["DISTANCE_KM"])
            wt = float(row["WEIGHT_TONNES"])
            mode = str(row["TRANSPORT_MODE"])
            sup_name = str(row["SUPPLIER_NAME"] or row["SUPPLIER_ID"])

            # Anomaly criteria: either extreme Z-score, high isolation forest score, or air payload surge
            is_anomaly = (iso_pred == -1) or (z > 1.8) or (mode == "Air" and tot_kg > 30000.0)

            if not is_anomaly:
                continue

            # Assign Severity
            if z >= 3.0 or tot_kg >= 45000.0 or (mode == "Air" and wt > 20.0):
                severity = "Critical"
                severity_score = 4
            elif z >= 2.0 or tot_kg >= 25000.0 or (mode == "Air" and wt > 10.0):
                severity = "High"
                severity_score = 3
            elif z >= 1.4 or iso_score < -0.05:
                severity = "Medium"
                severity_score = 2
            else:
                severity = "Low"
                severity_score = 1

            # Filter by min_severity if requested
            severity_order = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}
            if min_severity and severity_order.get(severity, 1) < severity_order.get(min_severity, 1):
                continue

            # Root cause explanation
            reasons = []
            if mode == "Air":
                reasons.append(f"High-carbon Air transport ({FACTORS['Air']} kg/t-km) chosen for substantial {wt:,.1f}t payload")
            if dist > 3000.0:
                reasons.append(f"Extended intercontinental transit distance ({dist:,.0f} km)")
            if wt > 20.0:
                reasons.append(f"Heavy industrial cargo volume ({wt:,.1f} tonnes) amplifying total tonne-kilometres")
            if row["SUSTAINABILITY_RATING"] == "C":
                reasons.append("Origin supplier holds Grade-C sustainability rating with historical emission variability")
            if not reasons:
                reasons.append(f"Total emissions {tot_kg:,.1f} kg exceed portfolio historical average by {z:.1f} standard deviations")

            root_cause = "; ".join(reasons)

            # Actionable recommendations
            if mode == "Air":
                recommendation = f"Evaluate immediate modal shift of shipment {row['SHIPMENT_ID']} to Rail or Road corridor to cut carbon by 83% to 95%."
            elif mode == "Road" and dist > 1200.0:
                recommendation = f"Route corridor ({row['ORIGIN']} ➔ {row['DESTINATION']}) exceeds 1,200 km; shift to electrified rail corridor."
            elif wt < 3.0:
                recommendation = "Consolidate low-tonnage LTL parcel into scheduled full container load (FCL) to eliminate redundant carbon."
            else:
                recommendation = "Audit carrier vehicle utilization and explore domestic nearshore supplier alternatives."

            anomalies.append({
                "shipment_id": row["SHIPMENT_ID"],
                "shipment_date": str(row["SHIPMENT_DATE"]),
                "supplier_id": str(row["SUPPLIER_ID"]),
                "supplier_name": sup_name,
                "origin": str(row["ORIGIN"]),
                "destination": str(row["DESTINATION"]),
                "transport_mode": mode,
                "distance_km": dist,
                "weight_tonnes": wt,
                "total_emissions_kg": tot_kg,
                "z_score": round(z, 2),
                "iso_score": round(iso_score, 4),
                "severity": severity,
                "severity_score": severity_score,
                "root_cause": root_cause,
                "recommendation": recommendation,
            })

        # Sort descending by severity and emissions
        anomalies.sort(key=lambda x: (x["severity_score"], x["total_emissions_kg"]), reverse=True)
        top_anomalies = anomalies[:top_n]

        # Sync critical/high anomalies to ALERTS table if requested
        if sync_to_alerts and top_anomalies:
            self._sync_alerts(top_anomalies)

        return top_anomalies

    def _sync_alerts(self, anomalies: List[Dict[str, Any]]):
        """Inserts critical and high severity anomalies into the ALERTS table."""
        for a in anomalies:
            if a["severity"] in ("Critical", "High"):
                sid = a["shipment_id"]
                # Check if already alerted
                chk = db.query(
                    "SELECT COUNT(*) AS CNT FROM CARBON.ALERTS WHERE RELATED_ENTITY_ID = ? AND ALERT_TYPE = 'ANOMALY'",
                    (sid,),
                )
                if not chk.empty and int(chk.iloc[0]["CNT"]) > 0:
                    continue

                title = f"Emission Anomaly Detected: {sid} ({a['severity']})"
                desc = f"Shipment {sid} ({a['transport_mode']}) emitted {a['total_emissions_kg']:,.1f} kg CO2e. {a['root_cause']}."
                now_str = datetime.now().isoformat()
                db.execute(
                    """
                    INSERT INTO CARBON.ALERTS
                    (ALERT_TYPE, SEVERITY, TITLE, DESCRIPTION, SUGGESTED_ACTION, RELATED_ENTITY_TYPE, RELATED_ENTITY_ID, STATUS, CREATED_AT)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    ("ANOMALY", a["severity"], title, desc, a["recommendation"], "SHIPMENT", sid, "UNREAD", now_str),
                )


# Global singleton instance
anomaly_detector = CarbonAnomalyDetector()


if __name__ == "__main__":
    print("=" * 60)
    print("  AI CARBON ANOMALY DETECTION REPORT")
    print("=" * 60)
    res = anomaly_detector.detect_anomalies(top_n=5)
    print(f"Total anomalies flagged: {len(res)}\n")
    for a in res:
        print(f"[{a['severity'].upper()}] {a['shipment_id']} ({a['transport_mode']}) | {a['total_emissions_kg']:,.1f} kg CO2e (Z={a['z_score']})")
        print(f"  Root Cause    : {a['root_cause']}")
        print(f"  Action Plan   : {a['recommendation']}\n")
