"""
Comprehensive Forecaster Evaluation Benchmark
Member 2 Task - Forecaster Metrics & Baseline Comparison (MAE, RMSE, MAPE, sMAPE)
"""

import json
from ml.forecaster import train_and_evaluate_forecaster


def run_forecaster_evaluation():
    print("=" * 70)
    print("  MEMBER 2: FORECAST MODEL EVALUATION REPORT")
    print("  Standard: Time-based split (chronological), compared with Naive baseline")
    print("=" * 70)

    results = train_and_evaluate_forecaster()
    b_metrics = results["baseline_metrics"]
    m_metrics = results["model_metrics"]

    print("\n1. SUMMARY METRICS COMPARISON TABLE:")
    print("-" * 70)
    print(f"{'Metric':<18} | {'Naive Baseline (Next=Last)':<26} | {'ML Ridge Forecaster':<20}")
    print("-" * 70)
    print(f"{'MAE (kg CO2e)':<18} | {b_metrics['MAE']:<26} | {m_metrics['MAE']:<20}")
    print(f"{'RMSE (kg CO2e)':<18} | {b_metrics['RMSE']:<26} | {m_metrics['RMSE']:<20}")
    print(f"{'MAPE (%)':<18} | {b_metrics['MAPE_pct']:<26} | {m_metrics['MAPE_pct']:<20}")
    print(f"{'sMAPE (%)':<18} | {b_metrics['sMAPE_pct']:<26} | {m_metrics['sMAPE_pct']:<20}")
    print("-" * 70)
    print(f"Overall Improvement: {results['improvement_pct']}% error reduction vs naive baseline.\n")

    return results


if __name__ == "__main__":
    run_forecaster_evaluation()
