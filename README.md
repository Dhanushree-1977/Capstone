# ML-Assisted Supply-Chain Carbon Footprint Tracker with an Agentic Recommendation Assistant on SAP HANA Cloud

An enterprise decision-support prototype for small and mid-sized businesses (SMEs) to track, estimate, forecast, and reduce Scope 3 transport-related carbon emissions using SAP HANA Cloud, Machine Learning, and Agentic AI.

---

## 👥 Equal Team Split & Division of Work

| Area | Member 1 (Teammate - Dhanushree) | Member 2 (Harsh) |
| :--- | :--- | :--- |
| **SAP HANA Cloud & Data** | Schema setup, synthetic data generation (`generate_data.py`), loading suppliers and shipments (`load_data.py`), initial database checks (`check_tables.py`). | `FORECASTS`, `ALTERNATIVES`, `CHAT_LOGS` tables (`create_member2_tables.py`), restricted app user (`create_app_user.py`), alternatives data loading (`load_member2_data.py`), query functions & database abstraction layer (`src/db.py`, `src/query_functions.py`). |
| **Machine Learning** | Factor-based emission calculations (`calculate_emissions.py`, `validate_emissions.py`), missing-data estimation helper (`ml/estimator.py`). | Time-series ML Forecaster (`ml/forecaster.py`) with chronological time-based split and Naive baseline comparison (next period = last period). |
| **Agent & Tools** | Basic data and calculation tools (`query_shipments`, `calculate_emissions`, `predict_missing_emissions`). | Agent core & routing (`agent/agent.py`), decision tools (`forecast_emissions`, `find_alternatives`, `generate_report`), and interaction logging (`CARBON.CHAT_LOGS`). |
| **Decision Support** | Emission totals and calculation validation. | Multi-objective trade-off recommendation engine (`src/recommendations.py`): CO2 saved vs cost difference (INR) vs lead time delay (days). |
| **MLOps & Monitoring** | Data verification scripts (`final_database_check.py`). | Automated data-quality & drift checks (`mlops/drift_check.py`), automated retraining loop & model version registry (`mlops/retrain_pipeline.py`), GitHub Actions CI/CD (`.github/workflows/retrain.yml`). |
| **Interface** | Dashboard KPIs and hotspot visualizations. | Interactive Streamlit Web Application (`app/streamlit_app.py`) with AI Chat, Trade-Off Scenario Explorer, Forecast Viewer, and MLOps Health dashboard. |
| **Evaluation** | Database integrity and emission calculations validation. | Forecast metrics (MAE, RMSE, MAPE, sMAPE vs Naive baseline), 50-question agent benchmark suite (`evaluation/evaluate_agent.py`), and portfolio reduction impact. |

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   Streamlit Web Application                 │
│  [💬 AI Agent Chat]  [⚖️ Trade-Offs]  [📈 Forecasts]  [🛡️ MLOps] │
└──────────────┬───────────────────────────────┬──────────────┘
               │                               │
               ▼                               ▼
    ┌────────────────────┐          ┌──────────────────────┐
    │ Carbon Agent Core  │          │ Recommendation Logic │
    │ (Intent & Routing) │          │ (CO2 vs Cost vs Time)│
    └──────────┬─────────┘          └──────────┬───────────┘
               │                               │
   ┌───────────┴───────────────────────────────┴───────────┐
   │                       Agent Tools                     │
   │  query_shipments | calculate_emissions | alternatives │
   │  forecast_emissions | generate_report  | predict_gap  │
   └───────────┬───────────────────────────────┬───────────┘
               │                               │
               ▼                               ▼
    ┌────────────────────┐          ┌──────────────────────┐
    │ Ridge Forecaster   │          │ Random Forest Gap    │
    │ (Time-based split) │          │ Filling Estimator    │
    └──────────┬─────────┘          └──────────┬───────────┘
               │                               │
               └───────────────┬───────────────┘
                               ▼
               ┌───────────────────────────────┐
               │    Database Abstraction Layer │
               │   SAP HANA Cloud / Local DB   │
               └───────────────────────────────┘
```

---

## 🗄️ Database Structure (11 Tables in CARBON Schema)

1. `CARBON.SUPPLIERS`: Master data of suppliers, locations, and sustainability ratings (`A`, `B`, `C`).
2. `CARBON.EMISSION_FACTORS`: Official GLEC emission factors (kg CO2e per tonne-km) by transport mode.
3. `CARBON.SHIPMENTS`: Logistics shipment records with distances, weights, and transport modes.
4. `CARBON.SHIPMENTS_TRUTH`: Complete reference values for ML evaluation and accuracy auditing.
5. `CARBON.EMISSION_RESULTS`: Calculated and estimated emissions per shipment (GLEC standard).
6. `CARBON.FORECASTS`: Multi-period forward predictions with upper and lower 90% confidence intervals.
7. `CARBON.ALTERNATIVES`: Sourcing and modal alternatives for low-carbon trade-off recommendations.
8. `CARBON.CHAT_LOGS`: Full history of user questions, tool calls, latencies, and user feedback ratings.
9. `CARBON.ALERTS`: Proactive emission anomaly notifications, threshold violations, and critical spikes.
10. `CARBON.GOALS`: Enterprise carbon reduction targets, modal caps, and science-based glidepaths.
11. `CARBON.RECOMMENDATIONS_STATE`: Persistent decarbonization initiatives register with live status tracking.

---

## 🚀 Setup & Execution Guide

### 1. Environment Configuration
Create or update your `.env` file from `.env.example`:
```env
HANA_HOST=your-instance.hanacloud.ondemand.com
HANA_PORT=443
HANA_USER=DBADMIN
HANA_PASSWORD=YourPassword123!
```
*(Note: If HANA credentials are omitted or the trial instance is stopped, the system automatically falls back to the embedded local SQLite database so development, testing, and demonstrations work seamlessly without interruption.)*

### 2. Virtual Environment Setup
Activate the pre-configured virtual environment:
```powershell
# Windows
F:\Capstone\.venv\Scripts\activate
```

### 3. Initialize Member 2 Database Tables
```powershell
python create_member2_tables.py
python create_app_user.py
python load_member2_data.py
```

### 4. Run Machine Learning & MLOps Modules
- **Train and evaluate Forecaster:**
  ```powershell
  python -m ml.forecaster
  ```
- **Run missing-data ML Estimator:**
  ```powershell
  python -m ml.estimator
  ```
- **Run Data Quality & Drift Monitoring:**
  ```powershell
  python -m mlops.drift_check
  ```
- **Trigger Retraining Pipeline & Model Registry:**
  ```powershell
  python -m mlops.retrain_pipeline
  ```

### 5. Run Evaluation Benchmarks & Live Verification
- **Conversational Agent Test Suite:**
  ```powershell
  python -m unittest tests/test_conversational_agent.py
  ```
- **Forecaster vs Naive Baseline benchmark:**
  ```powershell
  python -m evaluation.evaluate_forecaster
  ```
- **50-Question Agent Benchmark:**
  ```powershell
  python -m evaluation.evaluate_agent
  ```
- **Automated CI/CD Test Suite:**
  ```powershell
  python -m unittest evaluation.test_benchmarks
  ```
- **Live Assistant Multi-Turn Demonstration:**
  ```powershell
  python run_assistant_demo.py
  ```

### 6. Launch the Interactive Web Application
```powershell
streamlit run app/streamlit_app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.
