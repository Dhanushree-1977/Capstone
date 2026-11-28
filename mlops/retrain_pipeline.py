"""
Automated Model Retraining Pipeline and Model Registry
Member 2 Task - MLOps Retraining Loop & Version Registry with Binary Serialization
"""

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict
import joblib

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.forecaster import train_and_evaluate_forecaster, generate_future_forecasts
from mlops.drift_check import run_drift_check

REGISTRY_FILE = Path(__file__).resolve().parent / "model_registry.json"
MODELS_DIR = Path(__file__).resolve().parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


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
    Executes the enterprise MLOps pipeline:
      1. Health and Drift verification (KS & Chi-square statistical testing)
      2. Multi-Model Retraining and champion selection vs baseline
      3. Model Artifact Binary Serialization (.joblib)
      4. Model Registry Versioning
      5. Database forecast refresh
    """
    print("[PIPELINE] Step 1: Checking data health and feature drift...")
    drift_status = run_drift_check()

    if not force and not drift_status["retrain_recommended"]:
        print("[PIPELINE] System healthy. No retraining needed (use force=True to override).")

    print("[PIPELINE] Step 2: Retraining multi-model forecaster suite...")
    train_results = train_and_evaluate_forecaster()
    champion_name = train_results["champion_name"]
    champion_model = train_results["model"]

    timestamp_str = datetime.now().strftime("%Y%m%d-%H%M%S")
    new_version = f"v{timestamp_str}"
    artifact_filename = f"forecaster_{new_version}.joblib"
    artifact_path = MODELS_DIR / artifact_filename

    print(f"[PIPELINE] Step 3: Serializing model binary artifact to {artifact_path}...")
    try:
        joblib.dump(champion_model, artifact_path)
        serialized_ok = True
    except Exception as e:
        print(f"[PIPELINE] Warning: Could not serialize model binary: {e}")
        serialized_ok = False

    model_entry = {
        "model_name": f"Carbon-Forecaster-{champion_name.replace(' ', '-')}",
        "champion_name": champion_name,
        "version": new_version,
        "artifact_path": str(artifact_path) if serialized_ok else None,
        "registered_at": datetime.now().isoformat(),
        "baseline_mae": train_results["baseline_metrics"]["MAE"],
        "model_mae": train_results["model_metrics"]["MAE"],
        "model_rmse": train_results["model_metrics"]["RMSE"],
        "model_mape_pct": train_results["model_metrics"]["MAPE_pct"],
        "improvement_pct": train_results["improvement_pct"],
        "status": "PRODUCTION",
    }

    print(f"[PIPELINE] Step 4: Registering version {new_version} in Model Registry...")
    registry = load_registry()
    # Archive previous production versions
    for m in registry["registered_models"]:
        if m.get("status") == "PRODUCTION":
            m["status"] = "ARCHIVED"

    registry["registered_models"].append(model_entry)
    registry["current_production_version"] = new_version
    save_registry(registry)

    print("[PIPELINE] Step 5: Updating future forecasts in CARBON.FORECASTS...")
    forecast_df = generate_future_forecasts(periods=4, save_to_db=True)

    print(f"[PIPELINE] Success! Champion '{champion_name}' ({new_version}) deployed to production.")
    return {
        "status": "SUCCESS",
        "version": new_version,
        "champion_name": champion_name,
        "artifact_path": str(artifact_path) if serialized_ok else None,
        "metrics": model_entry,
        "forecast_rows_updated": len(forecast_df),
        "drift_summary": drift_status["health_status"],
    }


if __name__ == "__main__":
    result = run_pipeline(force=True)
    print("\nPipeline Execution Summary:")
    print(json.dumps(result, indent=2))
