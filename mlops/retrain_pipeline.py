"""
Automated Model Retraining Pipeline and Model Registry
Member 2 Task - MLOps Retraining Loop & Version Registry
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict
from ml.forecaster import train_and_evaluate_forecaster, generate_future_forecasts
from mlops.drift_check import run_drift_check

REGISTRY_FILE = Path(__file__).resolve().parent / "model_registry.json"


def load_registry() -> Dict[str, Any]:
    if REGISTRY_FILE.exists():
        with open(REGISTRY_FILE, "r") as f:
            return json.load(f)
    return {"registered_models": [], "current_production_version": None}


def save_registry(data: Dict[str, Any]):
    with open(REGISTRY_FILE, "w") as f:
        json.dump(data, f, indent=2)


def run_pipeline(force: bool = False) -> Dict[str, Any]:
    """
    Executes the MLOps pipeline:
      1. Health and Drift verification
      2. Model Retraining and validation vs baseline
      3. Model Registry Versioning
      4. Database forecast refresh
    """
    print("[PIPELINE] Step 1: Checking data health and feature drift...")
    drift_status = run_drift_check()

    if not force and not drift_status["retrain_recommended"]:
        print("[PIPELINE] System healthy. No retraining needed (use force=True to override).")

    print("[PIPELINE] Step 2: Retraining forecaster...")
    train_results = train_and_evaluate_forecaster()

    new_version = f"v{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    model_entry = {
        "model_name": "Carbon-Forecaster-Ridge",
        "version": new_version,
        "registered_at": datetime.now().isoformat(),
        "baseline_mae": train_results["baseline_metrics"]["MAE"],
        "model_mae": train_results["model_metrics"]["MAE"],
        "model_rmse": train_results["model_metrics"]["RMSE"],
        "model_mape_pct": train_results["model_metrics"]["MAPE_pct"],
        "improvement_pct": train_results["improvement_pct"],
        "status": "PRODUCTION",
    }

    print(f"[PIPELINE] Step 3: Registering version {new_version} in Model Registry...")
    registry = load_registry()
    # Archive previous production versions
    for m in registry["registered_models"]:
        if m.get("status") == "PRODUCTION":
            m["status"] = "ARCHIVED"

    registry["registered_models"].append(model_entry)
    registry["current_production_version"] = new_version
    save_registry(registry)

    print("[PIPELINE] Step 4: Updating future forecasts in CARBON.FORECASTS...")
    forecast_df = generate_future_forecasts(periods=4, save_to_db=True)

    print(f"[PIPELINE] Success! Model {new_version} deployed to production.")
    return {
        "status": "SUCCESS",
        "version": new_version,
        "metrics": model_entry,
        "forecast_rows_updated": len(forecast_df),
        "drift_summary": drift_status["health_status"],
    }


if __name__ == "__main__":
    result = run_pipeline(force=True)
    print("\nPipeline Execution Summary:")
    print(json.dumps(result, indent=2))
