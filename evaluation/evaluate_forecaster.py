"""
Comprehensive Forecaster Evaluation Benchmark
Member 2 Task - Forecaster Metrics & Multi-Model Competition (MAE, RMSE, MAPE, sMAPE)
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.forecaster import train_and_evaluate_forecaster


def run_forecaster_evaluation():
    print("=" * 75)
    print("  MEMBER 2: TIME-SERIES FORECAST MODEL COMPETITION REPORT")
    print("  Standard: Chronological Time-based split (75% Train, 25% Test)")
    print("=" * 75)

    results = train_and_evaluate_forecaster()
    b_metrics = results["baseline_metrics"]
    m_metrics = results["model_metrics"]

    print(f"\n🏆 Selected Champion Model : {results['champion_name']}")
    print(f"📊 Accuracy Gain vs Naive : {results['improvement_pct']}% MAE error reduction\n")

    print("1. MULTI-MODEL COMPETITION LEADERBOARD:")
    print("-" * 75)
    print(f"{'Model Name':<30} | {'MAE (kg)':<12} | {'RMSE (kg)':<12} | {'sMAPE (%)':<10} | {'Status'}")
    print("-" * 75)
    for row in results["model_comparison_table"]:
        print(f"{row['Model']:<30} | {row['MAE']:<12,.1f} | {row['RMSE']:<12,.1f} | {row['sMAPE_pct']:<10.1f} | {row['Status']}")
    print("-" * 75)

    print("\n2. CHAMPION VS NAIVE BASELINE METRIC COMPARISON:")
    print("-" * 75)
    print(f"{'Metric':<18} | {'Naive Baseline (Next=Last)':<26} | {'Champion Model':<20}")
    print("-" * 75)
    print(f"{'MAE (kg CO2e)':<18} | {b_metrics['MAE']:<26,.1f} | {m_metrics['MAE']:<20,.1f}")
    print(f"{'RMSE (kg CO2e)':<18} | {b_metrics['RMSE']:<26,.1f} | {m_metrics['RMSE']:<20,.1f}")
    print(f"{'MAPE (%)':<18} | {b_metrics['MAPE_pct']:<26.1f} | {m_metrics['MAPE_pct']:<20.1f}")
    print(f"{'sMAPE (%)':<18} | {b_metrics['sMAPE_pct']:<26.1f} | {m_metrics['sMAPE_pct']:<20.1f}")
    print("-" * 75)
    print(f"Outcome: {results['improvement_pct']}% error reduction achieved.\n")

    return results


if __name__ == "__main__":
    run_forecaster_evaluation()
