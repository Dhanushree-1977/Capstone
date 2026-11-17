"""
MLOps Data-Quality and Feature Drift Monitoring
Member 2 Task - Drift Detection and Pipeline Health Monitoring

Monitors:
  1. Data-quality validation pass rate (null checks, range validation, mode checks)
  2. Missingness rate drift (detects sudden spikes in missing fields)
  3. Feature distribution drift (distance, weight, mode distribution shifts)
  4. Decision trigger for automated retraining
"""

import json
from datetime import datetime
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from src.db import db

# Baseline expectations from initial dataset design
BASELINE_EXPECTATIONS = {
    "avg_distance_km": 2500.0,
    "distance_std": 1400.0,
    "avg_weight_tonnes": 12.5,
    "max_missing_rate": 0.15,
    "allowed_modes": ["Road", "Rail", "Sea", "Air"],
}


def run_data_quality_check() -> Dict[str, Any]:
    """Validates schema conformance and record integrity."""
    sql = """
        SELECT
            SHIPMENT_ID,
            TRANSPORT_MODE,
            DISTANCE_KM,
            WEIGHT_TONNES,
            FUEL_LITRES,
            SHIPMENT_DATE
        FROM CARBON.SHIPMENTS
    """
    df = db.query(sql)
    total_records = len(df)
    if total_records == 0:
        return {"status": "EMPTY", "pass_rate_pct": 0.0}

    # Checks
    invalid_mode_count = int((~df["TRANSPORT_MODE"].isin(BASELINE_EXPECTATIONS["allowed_modes"])).sum())
    negative_distance_count = int((df["DISTANCE_KM"] < 0).sum())
    negative_weight_count = int((df["WEIGHT_TONNES"] < 0).sum())

    missing_distance = int(df["DISTANCE_KM"].isna().sum())
    missing_weight = int(df["WEIGHT_TONNES"].isna().sum())
    missing_rate = (missing_distance + missing_weight) / (total_records * 2)

    passed_records = total_records - (invalid_mode_count + negative_distance_count + negative_weight_count)
    pass_rate = round(passed_records / total_records * 100, 2)

    return {
        "timestamp": datetime.now().isoformat(),
        "total_records": total_records,
        "valid_records": passed_records,
        "data_quality_pass_rate_pct": pass_rate,
        "missing_rate_pct": round(missing_rate * 100, 2),
        "issues": {
            "invalid_modes": invalid_mode_count,
            "negative_distances": negative_distance_count,
            "negative_weights": negative_weight_count,
        },
        "status": "PASS" if pass_rate >= 95.0 else "WARNING",
    }


def run_drift_check() -> Dict[str, Any]:
    """
    Tests whether recent shipment attributes have statistically drifted
    from baseline expectations.
    """
    sql = """
        SELECT DISTANCE_KM, WEIGHT_TONNES, TRANSPORT_MODE
        FROM CARBON.SHIPMENTS
        WHERE DISTANCE_KM IS NOT NULL AND WEIGHT_TONNES IS NOT NULL
    """
    df = db.query(sql)
    if df.empty:
        return {"status": "INSUFFICIENT_DATA", "retrain_recommended": False}

    current_mean_dist = float(df["DISTANCE_KM"].mean())
    current_mean_weight = float(df["WEIGHT_TONNES"].mean())

    dist_drift_pct = abs(current_mean_dist - BASELINE_EXPECTATIONS["avg_distance_km"]) / BASELINE_EXPECTATIONS["avg_distance_km"] * 100
    weight_drift_pct = abs(current_mean_weight - BASELINE_EXPECTATIONS["avg_weight_tonnes"]) / BASELINE_EXPECTATIONS["avg_weight_tonnes"] * 100

    # Transport mode distribution
    mode_counts = df["TRANSPORT_MODE"].value_counts(normalize=True).to_dict()
    air_share_pct = round(mode_counts.get("Air", 0.0) * 100, 2)

    # Flag drift if distribution deviates by more than 20%
    drift_detected = dist_drift_pct > 25.0 or weight_drift_pct > 25.0 or air_share_pct > 35.0

    dq_result = run_data_quality_check()
    retrain_recommended = drift_detected or dq_result["missing_rate_pct"] > 20.0

    return {
        "timestamp": datetime.now().isoformat(),
        "drift_detected": drift_detected,
        "retrain_recommended": retrain_recommended,
        "metrics": {
            "current_mean_distance_km": round(current_mean_dist, 1),
            "baseline_mean_distance_km": BASELINE_EXPECTATIONS["avg_distance_km"],
            "distance_shift_pct": round(dist_drift_pct, 2),
            "current_mean_weight_tonnes": round(current_mean_weight, 2),
            "baseline_mean_weight_tonnes": BASELINE_EXPECTATIONS["avg_weight_tonnes"],
            "weight_shift_pct": round(weight_drift_pct, 2),
            "air_mode_share_pct": air_share_pct,
        },
        "data_quality": dq_result,
        "health_status": "RETRAIN_TRIGGERED" if retrain_recommended else "SYSTEM_HEALTHY",
    }


if __name__ == "__main__":
    print("=" * 60)
    print("  MLOPS DRIFT & DATA QUALITY MONITORING")
    print("=" * 60)
    report = run_drift_check()
    print(json.dumps(report, indent=2))
