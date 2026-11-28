"""
MLOps Data-Quality and Statistical Feature Drift Monitoring
Member 2 Task - Drift Detection and Pipeline Health Monitoring

Monitors:
  1. Data-quality validation pass rate (null checks, range validation, mode checks)
  2. Missingness rate drift (detects sudden spikes in missing fields)
  3. Continuous Feature Statistical Drift (Two-sample Kolmogorov-Smirnov test on Distance and Weight)
  4. Categorical Feature Drift (Chi-Square test on Transport Mode distribution)
  5. Decision trigger for automated retraining
"""

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.db import db

# Baseline expectations from initial dataset design
BASELINE_EXPECTATIONS = {
    "avg_distance_km": 2500.0,
    "distance_std": 1400.0,
    "avg_weight_tonnes": 12.5,
    "max_missing_rate": 0.15,
    "allowed_modes": ["Road", "Rail", "Sea", "Air"],
    "expected_mode_proportions": {
        "Road": 0.35,
        "Air": 0.25,
        "Rail": 0.20,
        "Sea": 0.20,
    },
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


def calculate_psi(expected: np.ndarray, actual: np.ndarray, num_buckets: int = 10) -> float:
    """
    Computes Population Stability Index (PSI) between reference baseline and production windows.
    PSI < 0.10: Stable / No drift
    0.10 <= PSI < 0.25: Moderate drift
    PSI >= 0.25: Significant drift requiring model recalibration
    """
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    percentiles = np.linspace(0, 100, num_buckets + 1)
    bins = np.percentile(expected, percentiles)
    bins[0] = -np.inf
    bins[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=bins)
    act_counts, _ = np.histogram(actual, bins=bins)

    exp_pct = (exp_counts + 1e-4) / (len(expected) + 1e-4 * num_buckets)
    act_pct = (act_counts + 1e-4) / (len(actual) + 1e-4 * num_buckets)

    psi_val = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(round(psi_val, 4))


def run_drift_check() -> Dict[str, Any]:
    """
    Performs rigorous statistical drift testing:
      1. Two-sample Kolmogorov-Smirnov test (ks_2samp) on continuous DISTANCE_KM & WEIGHT_TONNES
      2. Population Stability Index (PSI) on continuous DISTANCE_KM & WEIGHT_TONNES
      3. Chi-Square goodness-of-fit (chisquare) on categorical TRANSPORT_MODE distribution
      4. Metric summary and automated retraining triggers
    """
    sql = """
        SELECT SHIPMENT_ID, SHIPMENT_DATE, DISTANCE_KM, WEIGHT_TONNES, TRANSPORT_MODE
        FROM CARBON.SHIPMENTS
        WHERE DISTANCE_KM IS NOT NULL AND WEIGHT_TONNES IS NOT NULL
        ORDER BY SHIPMENT_DATE ASC
    """
    df = db.query(sql)
    if df.empty or len(df) < 10:
        return {"status": "INSUFFICIENT_DATA", "retrain_recommended": False, "metrics": {}}

    # Split chronologically into Reference Baseline (earlier 70%) and Production Window (recent 30%)
    split_idx = int(len(df) * 0.70)
    df_ref = df.iloc[:split_idx]
    df_prod = df.iloc[split_idx:]

    current_mean_dist = float(df["DISTANCE_KM"].mean())
    current_mean_weight = float(df["WEIGHT_TONNES"].mean())

    dist_drift_pct = abs(current_mean_dist - BASELINE_EXPECTATIONS["avg_distance_km"]) / BASELINE_EXPECTATIONS["avg_distance_km"] * 100
    weight_drift_pct = abs(current_mean_weight - BASELINE_EXPECTATIONS["avg_weight_tonnes"]) / BASELINE_EXPECTATIONS["avg_weight_tonnes"] * 100

    # 1. Kolmogorov-Smirnov Test & PSI on Distance (continuous)
    ks_dist_res = stats.ks_2samp(df_ref["DISTANCE_KM"], df_prod["DISTANCE_KM"])
    ks_dist_stat = round(float(ks_dist_res.statistic), 4)
    ks_dist_p = round(float(ks_dist_res.pvalue), 4)
    ks_dist_drift = ks_dist_p < 0.05
    psi_dist = calculate_psi(df_ref["DISTANCE_KM"].values, df_prod["DISTANCE_KM"].values)

    # 2. Kolmogorov-Smirnov Test & PSI on Weight (continuous)
    ks_wt_res = stats.ks_2samp(df_ref["WEIGHT_TONNES"], df_prod["WEIGHT_TONNES"])
    ks_wt_stat = round(float(ks_wt_res.statistic), 4)
    ks_wt_p = round(float(ks_wt_res.pvalue), 4)
    ks_wt_drift = ks_wt_p < 0.05
    psi_wt = calculate_psi(df_ref["WEIGHT_TONNES"].values, df_prod["WEIGHT_TONNES"].values)

    # 3. Chi-Square Test on Transport Mode (categorical)
    modes = BASELINE_EXPECTATIONS["allowed_modes"]
    obs_counts = df_prod["TRANSPORT_MODE"].value_counts()
    n_prod = len(df_prod)
    f_obs = [obs_counts.get(m, 0) for m in modes]
    f_exp = [BASELINE_EXPECTATIONS["expected_mode_proportions"][m] * n_prod for m in modes]

    # Add small epsilon to avoid divide by zero if empty
    f_exp = [max(1.0, val) for val in f_exp]
    f_obs = [max(0.1, float(val)) for val in f_obs]
    chi2_res = stats.chisquare(f_obs=f_obs, f_exp=f_exp)
    chi2_stat = round(float(chi2_res.statistic), 4)
    chi2_p = round(float(chi2_res.pvalue), 4)
    chi2_drift = chi2_p < 0.05

    statistical_drift_detected = ks_dist_drift or ks_wt_drift or chi2_drift or psi_dist >= 0.25 or psi_wt >= 0.25

    # Mode proportions
    mode_counts = df["TRANSPORT_MODE"].value_counts(normalize=True).to_dict()
    air_share_pct = round(mode_counts.get("Air", 0.0) * 100, 2)

    dq_result = run_data_quality_check()
    drift_detected = statistical_drift_detected or dist_drift_pct > 25.0 or weight_drift_pct > 25.0 or air_share_pct > 35.0
    retrain_recommended = drift_detected or dq_result["missing_rate_pct"] > 20.0

    return {
        "timestamp": datetime.now().isoformat(),
        "drift_detected": drift_detected,
        "retrain_recommended": retrain_recommended,
        "statistical_tests": {
            "ks_distance": {
                "test": "Two-Sample Kolmogorov-Smirnov",
                "statistic": ks_dist_stat,
                "p_value": ks_dist_p,
                "drift_flag": ks_dist_drift,
                "interpretation": "Distribution significantly shifted" if ks_dist_drift else "Stable",
            },
            "psi_distance": {
                "test": "Population Stability Index (PSI)",
                "psi_value": psi_dist,
                "drift_flag": psi_dist >= 0.25,
                "interpretation": "Significant Drift" if psi_dist >= 0.25 else ("Moderate Drift" if psi_dist >= 0.10 else "Stable"),
            },
            "ks_weight": {
                "test": "Two-Sample Kolmogorov-Smirnov",
                "statistic": ks_wt_stat,
                "p_value": ks_wt_p,
                "drift_flag": ks_wt_drift,
                "interpretation": "Distribution significantly shifted" if ks_wt_drift else "Stable",
            },
            "psi_weight": {
                "test": "Population Stability Index (PSI)",
                "psi_value": psi_wt,
                "drift_flag": psi_wt >= 0.25,
                "interpretation": "Significant Drift" if psi_wt >= 0.25 else ("Moderate Drift" if psi_wt >= 0.10 else "Stable"),
            },
            "chi2_transport_mode": {
                "test": "Chi-Square Goodness-of-Fit",
                "statistic": chi2_stat,
                "p_value": chi2_p,
                "drift_flag": chi2_drift,
                "interpretation": "Mode proportions shifted" if chi2_drift else "Stable",
            },
        },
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
