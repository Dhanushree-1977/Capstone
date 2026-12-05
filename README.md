# CarbonIQ / CARBONWISE — Supply-Chain Carbon Footprint Tracker & Agentic AI Platform

An enterprise decision-support platform for tracking, estimating, forecasting, and reducing **Scope 3 transport-related carbon emissions** (GHG Protocol Scope 3 Categories 4 & 9), built with **SAP HANA Cloud** (with automatic local **SQLite** fallback), **Machine Learning**, **TOPSIS Multi-Objective Optimization**, **MLOps Drift Governance**, and a **Context-Aware Conversational AI Assistant**.

---

## 📋 Table of Contents

- [Key Capabilities](#-key-capabilities)
- [System Architecture](#-system-architecture)
- [Application Screens & Navigation](#-application-screens--navigation)
- [Machine Learning, Optimization & Agentic AI Modules](#-machine-learning-optimization--agentic-ai-modules)
- [Database Structure (`CARBON` Schema)](#-database-structure-carbon-schema)
- [MLOps & CI/CD Automation](#-mlops--cicd-automation)
- [Project Structure](#-project-structure)
- [Setup & Execution Guide](#-setup--execution-guide)
- [Testing & Benchmarks](#-testing--benchmarks)
- [Documentation & License](#-documentation--license)
- [Team Split & Division of Work](#-team-split--division-of-work)

---

## ✨ Key Capabilities

- **Dual-Mode Database Resilience (`src/db.py`)**: Connects to **SAP HANA Cloud** (`hdbcli`) when `HANA_HOST`, `HANA_USER`, and `HANA_PASSWORD` are configured; automatically falls back to an embedded SQLite database (`carbon_local.db`) seeded from the repository CSVs (`suppliers.csv`, `emission_factors.csv`, `shipments.csv`, `shipments_truth.csv`, `alternatives.csv`) when HANA credentials are omitted or unreachable.
- **Scope 3 Carbon Accounting & Gap Filling (`calculate_emissions.py`, `ml/estimator.py`)**: Calculates shipment emissions using mode-specific factors (`Air: 0.60`, `Road: 0.10`, `Rail: 0.025`, `Sea: 0.015` kg CO2e/tonne-km) across 500 shipment records, 8 global suppliers, and 16 global city hubs, and imputes missing distance/weight records using route-corridor geocoding, Haversine distance, supplier load profiling, and a `RandomForestRegressor`.
- **Multi-Model Time-Series Forecasting (`ml/forecaster.py`)**: Aggregates historical emissions weekly (`W-MON`) with a chronological 75%/25% train-test split, compares 5 candidate models against a Naive persistence baseline, selects the champion minimizing out-of-sample MAE, generates 90% confidence intervals (`LOWER_KG`, `UPPER_KG`), and supports hierarchical breakdowns (Total, Transport Mode, Supplier).
- **Multi-Objective Decarbonization & TOPSIS (`src/recommendations.py`, `ml/what_if_simulator.py`)**: Evaluates modal shifts and nearshoring alternatives across CO2e saved (kg and %), cost impact (INR), and lead-time delta (days) using TOPSIS rankings (`Balanced`, `Carbon-First`, `Cost-First`, `Speed-First`), a greedy Carbon Budget Simulator, and interactive What-If scenario modeling.
- **AI Anomaly Detection & Root Cause Attribution (`ml/anomaly_detector.py`, `agent/root_cause_analyzer.py`)**: Combines multivariate `IsolationForest` (`contamination=0.08`), statistical Z-scores, and mode-corridor deviation ratios with period-over-period decomposition (mode shift, volume surge, route elongation, and supplier concentration).
- **Context-Aware Conversational AI Assistant (`agent/`)**: Multi-turn `CarbonAgent` with intent classification, entity extraction, greeting/out-of-scope guardrails, session memory, 15 grounded database/ML tools, interaction logging (`CARBON.CHAT_LOGS`), and optional backend LLM integration (`LLMClient`) with a deterministic local grounded synthesis fallback.
- **ESG Reporting & Planetary Impact Visualization (`src/esg_report_generator.py`, `src/canopy_impact.py`)**: Generates Scope 3 Category 4 & 9 disclosures (Excel workbook, printable HTML/PDF report, activity CSV) and renders the 3D Canopy Planetary Impact Globe across Launch (`2025`), 5-year (`2028`), and 10-year (`2035`) horizons.

---

## 🏗️ System Architecture

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                 Streamlit Web App (app/streamlit_app.py)                     │
│  13 Views: Dashboard | Shipments | Anomalies | What-If | Forecasts | AI Chat │
│  Suppliers | Goals | Actions | Recommendations | ESG & Health | Logs | Auth  │
└───────────────┬──────────────────────────────────────────┬───────────────────┘
                │                                          │
                ▼                                          ▼
┌───────────────────────────────┐          ┌───────────────────────────────────┐
│      CarbonAgent Core         │          │   Decision & Analytics Engines    │
│  - IntentRecognizer           │          │  - TOPSIS & Budget Simulator      │
│  - ContextManager (Memory)    │          │  - WhatIfSimulator                │
│  - ResponseGenerator / LLM    │          │  - CarbonAnomalyDetector          │
│  - RootCauseAnalyzer          │          │  - Supplier Intelligence & Goals  │
│  - 15 Grounded Agent Tools    │          │  - ESGReportGenerator & Canopy 3D │
└───────────────┬───────────────┘          └───────────────┬───────────────────┘
                │                                          │
                └────────────────────┬─────────────────────┘
                                     ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                     ML & MLOps Pipelines (ml/, mlops/)                       │
│  - EmissionEstimator (Haversine + Corridor Maps + RandomForestRegressor)     │
│  - Forecaster Suite (Naive, 3W-SMA, ExpSmooth, Ridge, RF, EnsembleBlend)     │
│  - Drift & Quality Checks (KS-test, Chi-Square, DataQualityEngine)           │
│  - Retraining Pipeline & Model Registry (mlops/model_registry.json + joblib) │
└────────────────────────────────────┬─────────────────────────────────────────┘
                                     ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                  Database Abstraction Layer (src/db.py)                      │
│       SAP HANA Cloud (CARBON schema via hdbcli)  ◄──►  SQLite (carbon_local.db)
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 🖥️ Application Screens & Navigation

The primary web interface (`app/streamlit_app.py`) includes Role-Based Access Control (RBAC) persona switching in the sidebar (`Logistics Planner`, `Sustainability Auditor`, `Platform Admin`) and 13 navigation views:

1. **Home Dashboard**: Executive KPIs, hotspot breakdowns by mode and supplier, missing-data indicators, and Canopy Planetary Impact Globe visualization.
2. **Shipment Management**: Shipment explorer, emissions calculation status, ML gap-filling inspection, and new shipment intake with automatic calculation/imputation.
3. **🚨 AI Anomaly Center**: Interactive `IsolationForest` and Z-score anomaly scatter plots alongside the `CARBON.ALERTS` notification center.
4. **What-If Simulator**: Single-leg and portfolio-level modal shift and tonnage growth scenario modeling with CO2e, cost (INR), and lead-time trade-offs.
5. **ML Predictions & Forecasts**: Multi-model leaderboard, chronological validation metrics, 90% confidence forecast intervals, and hierarchical forecasts (Total / Mode / Supplier).
6. **AI Assistant**: Multi-turn conversational interface backed by `CarbonAgent`, showing tool provenance, data classification, latency, and suggested follow-ups.
7. **Supplier Intelligence**: Multi-dimensional supplier scorecards (0–100 Sustainability Index, emission intensity, completeness, modal mix) and head-to-head comparison.
8. **Carbon Goals & Budget**: Enterprise reduction targets and emission caps tracked against live actuals in `CARBON.GOALS`.
9. **Decarbonization Actions**: Persistent action register (`CARBON.RECOMMENDATIONS_STATE`) with `Pending`, `In Progress`, and `Completed` workflow tracking.
10. **Alternative Recommendations**: TOPSIS multi-criteria trade-off space, 3D visualization, nearshoring options (`CARBON.ALTERNATIVES`), and Carbon Budget Simulator.
11. **ESG Reports & Data Health**: Scope 3 Category 4 & 9 reporting downloads, `DataQualityEngine` provenance audits, statistical drift status, and MLOps model registry inspection.
12. **Chat History & Reports**: Audit log of `CARBON.CHAT_LOGS` interactions with user feedback rating updates.
13. **Sign In / Keylight Access**: Authentication view paired with `login.html` / `public/index.html`.

*(A simpler legacy/Member-1 standalone Streamlit view is also available at `app.py` for direct SAP HANA Cloud testing.)*

---

## 🧠 Machine Learning, Optimization & Agentic AI Modules

### 1. Missing-Data Emission Estimator (`ml/estimator.py`)
- Uses a 3-tier fallback for missing distances: `(ORIGIN, DESTINATION, TRANSPORT_MODE)` corridor mean -> `(ORIGIN, DESTINATION)` pair mean -> GPS Haversine great-circle distance across 16 global hubs (`CITY_COORDINATES`) -> dataset average.
- Imputes missing weights from supplier-specific historical load averages (`SUPPLIER_ID`).
- Trains a `RandomForestRegressor` (`n_estimators=75`, `max_depth=6`, `random_state=42`) against `CARBON.SHIPMENTS_TRUTH` and benchmarks at 10%, 30%, and 50% missingness.

### 2. Multi-Model Forecaster (`ml/forecaster.py`)
- Aggregates `CARBON.SHIPMENTS` + `CARBON.EMISSION_RESULTS` into weekly (`W-MON`) periods with a 75% train / 25% test chronological split.
- Engineers lag features (`lag_1`–`lag_4`), `rolling_mean_3`, `rolling_std_3`, Fourier calendar terms (`sin_week`, `cos_week`), and exogenous logistics indicators (`holiday_rush_indicator`, `quarter_end_indicator`, `fuel_price_index`).
- Evaluates 6 models using `MAE`, `RMSE`, `MAPE_pct`, and `sMAPE_pct`:
  1. Naive Baseline (`Next = Last`)
  2. 3-Week Rolling Moving Average
  3. Holt / Simple Exponential Smoothing (`alpha=0.35`)
  4. Regularized Ridge Regressor (`StandardScaler` + `Ridge(alpha=5.0)`)
  5. Random Forest Forecaster (`n_estimators=50`, `max_depth=4`)
  6. `EnsembleBlendModel` (50% Random Forest + 50% 3-week moving average)
- Selects the lowest-MAE champion and writes forward predictions with 90% confidence intervals (`1.645 * std_err * sqrt(step)`) to `CARBON.FORECASTS`.

### 3. TOPSIS & Trade-Off Optimization (`src/recommendations.py`)
- Benchmarks cost (`INR/tonne-km`) and transit speed (`km/day` + base days) for `Air`, `Road`, `Rail`, and `Sea`.
- Computes TOPSIS rankings maximizing CO2 saved and cost savings while minimizing lead-time delay across four weight profiles:
  - `Balanced`: `[0.40, 0.30, 0.30]`
  - `Carbon-First`: `[0.70, 0.15, 0.15]`
  - `Cost-First`: `[0.20, 0.60, 0.20]`
  - `Speed-First`: `[0.20, 0.20, 0.60]`

### 4. Conversational Agent & Tools (`agent/`)
- `IntentRecognizer` handles 12 `IntentType` categories (`greeting`, `emissions`, `shipments`, `suppliers`, `transport`, `forecasting`, `optimization`, `esg_reports`, `calculation`, `gap_filling`, `follow_up`, `out_of_scope`) and extracts entities (modes, cities, supplier IDs, numeric weights/distances).
- `CarbonAgent` exposes 15 grounded tools in `agent/agent_tools.py` (with JSON schemas in `agent/tool_schemas.py`):
  `forecast_emissions`, `find_alternatives`, `generate_report`, `query_shipments`, `calculate_emissions`, `predict_missing_emissions`, `dynamic_sql_query`, `get_sourcing_recommendations`, `simulate_budget`, `detect_anomalies`, `simulate_what_if`, `get_supplier_scorecards_tool`, `get_goals_status`, `analyze_root_cause_tool`, `get_recommendations_tool`.
- `LLMClient` (`agent/llm_client.py`) optionally calls an OpenAI-compatible chat completions API via backend environment variables (`OPENAI_API_KEY` / `LLM_API_KEY`, `LLM_PROVIDER`, `LLM_MODEL`) and automatically falls back to `ResponseGenerator` local grounded synthesis when no key is configured.

---

## 🗄️ Database Structure (`CARBON` Schema)

All 11 tables live in the `CARBON` schema on SAP HANA Cloud and are mirrored in `carbon_local.db` for local SQLite fallback:

| # | Table Name | Purpose & Key Details |
| :-: | :--- | :--- |
| 1 | `CARBON.SUPPLIERS` | 8 supplier master records (`SUP001`–`SUP008`) with country, region, and sustainability rating (`A`, `B`, `C`). |
| 2 | `CARBON.EMISSION_FACTORS` | Mode factors (`Road`: `0.10`, `Rail`: `0.025`, `Sea`: `0.015`, `Air`: `0.60` kg CO2e/tonne-km). |
| 3 | `CARBON.SHIPMENTS` | 500 synthetic shipment records across 2025 with origin, destination, mode, distance, weight, and fuel (including intentional missingness). |
| 4 | `CARBON.SHIPMENTS_TRUTH` | Complete ground-truth distance, weight, fuel, and emission values for evaluating `ml/estimator.py`. |
| 5 | `CARBON.EMISSION_RESULTS` | Computed/imputed `TOTAL_EMISSIONS_KG`, `EMISSIONS_PER_TONNE_KM`, and `CALCULATION_METHOD`. |
| 6 | `CARBON.FORECASTS` | Multi-period predictions (`PREDICTED_KG`, `LOWER_KG`, `UPPER_KG`, `MODEL_VERSION`, `CREATED_AT`). |
| 7 | `CARBON.ALTERNATIVES` | 20 material-level sourcing and modal alternatives (`COST_INR`, `LEAD_TIME_DAYS`, `ALT_SUPPLIER_ID`, `ALT_MODE`). |
| 8 | `CARBON.CHAT_LOGS` | Assistant audit trail (`ASKED_AT`, `QUESTION`, `TOOL_USED`, `ANSWER`, `RESPONSE_MS`, `FEEDBACK`). |
| 9 | `CARBON.ALERTS` | Anomaly alerts and threshold notifications (`SEVERITY`, `STATUS`, `SUGGESTED_ACTION`). |
| 10 | `CARBON.GOALS` | Carbon reduction percentage targets and emission caps (`BASELINE_VALUE`, `CURRENT_VALUE`, `TARGET_VALUE`). |
| 11 | `CARBON.RECOMMENDATIONS_STATE` | Persistent decarbonization initiatives (`Pending`, `In Progress`, `Completed`) with CO2 and INR impact. |

---

## ⚙️ MLOps & CI/CD Automation

- **Data Quality & Statistical Drift (`mlops/drift_check.py`, `mlops/data_quality.py`)**:
  - Validates transport mode conformance (`Road`, `Rail`, `Sea`, `Air`), non-negative distance/weight values, pass rate (`>= 95.0%`), and missingness rate.
  - Runs two-sample Kolmogorov-Smirnov (`scipy.stats.ks_2samp`) tests on `DISTANCE_KM` and `WEIGHT_TONNES`, plus Chi-Square tests on `TRANSPORT_MODE` proportions to trigger retraining recommendations.
- **Automated Retraining & Registry (`mlops/retrain_pipeline.py`)**:
  - Re-runs drift checks, retrains the multi-model forecaster suite, serializes the champion model to `mlops/models/forecaster_<version>.joblib`, updates `mlops/model_registry.json` (archiving previous `PRODUCTION` versions), and refreshes `CARBON.FORECASTS`.
- **GitHub Actions Workflows**:
  - [`.github/workflows/ci.yml`](.github/workflows/ci.yml): Runs on push/PR to `main` and `master` (Python 3.11) — executes `unittest discover tests`, `evaluation/test_benchmarks.py`, and `mlops/drift_check.py`.
  - [`.github/workflows/retrain.yml`](.github/workflows/retrain.yml): Runs weekly on Mondays at `02:00 UTC` (and on manual `workflow_dispatch`) — executes `mlops.drift_check`, `mlops.retrain_pipeline`, and `pytest` across `tests/` and `evaluation/`.

---

## 📁 Project Structure

```text
Capstone/
├── .github/workflows/          # CI tests (ci.yml) & weekly MLOps retraining (retrain.yml)
├── agent/                      # CarbonAgent, IntentRecognizer, ContextManager, LLMClient, RootCauseAnalyzer, 15 tools
├── app/
│   └── streamlit_app.py        # Main 13-screen CarbonIQ / CARBONWISE Streamlit application
├── docs/                       # Technical report, User Guide (MD/PDF), Mermaid diagrams, figures, screenshots
├── evaluation/                 # 50-question agent benchmark, forecaster benchmark, pytest CI wrapper
├── ml/                         # estimator.py, forecaster.py, anomaly_detector.py, what_if_simulator.py
├── mlops/                      # drift_check.py, data_quality.py, retrain_pipeline.py, model_registry.json, models/
├── public/                     # Static Keylight auth page (index.html, styles/keylight_login.css)
├── src/                        # db.py, query_functions.py, recommendations.py, supplier_intelligence.py,
│                               # goal_tracker.py, alert_manager.py, recommendations_manager.py,
│                               # esg_report_generator.py, canopy_impact.py, auth.py, auth_ui.py, style_loader.py
├── styles/                     # Dedicated CSS stylesheets (main.css, auth.css, auth_gate.css,
│                               # hero_3d.css, neural_4d.css, esg_report.css, standalone_app.css)
├── tests/                      # Unit & integration tests (canopy impact, conversational agent, Member 2 suite)
├── app.py                      # Standalone HANA Streamlit dashboard script
├── calculate_emissions.py      # Factor-based emission computation for SAP HANA Cloud
├── create_app_user.py          # Restricted SAP HANA application user provisioning
├── create_member2_tables.py    # DDL script for FORECASTS, ALTERNATIVES, CHAT_LOGS on SAP HANA Cloud
├── final_database_check.py     # End-to-end SAP HANA table and record verification
├── generate_data.py            # Reproducible synthetic dataset generator (seed=42, 500 shipments)
├── load_data.py                # Loads suppliers, emission factors, shipments, and truth data to HANA
├── load_member2_data.py        # Loads alternatives.csv into CARBON.ALTERNATIVES on HANA
├── run_assistant_demo.py       # Multi-turn CLI demonstration of CarbonAgent
├── validate_emissions.py       # Emission calculation validation against SHIPMENTS_TRUTH
├── .env.example                # Environment variable template
├── pytest.ini                  # Pytest configuration (pythonpath = ., testpaths = tests)
└── requirements.txt            # Python dependencies
```

---

## 🚀 Setup & Execution Guide

### 1. Create & Activate Virtual Environment and Install Dependencies
```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables (`.env`)
Copy `.env.example` to `.env` and fill in your credentials as needed:
```env
# SAP HANA Cloud Configuration (optional — omit to use local SQLite fallback carbon_local.db)
HANA_HOST=your-hana-instance.hanacloud.ondemand.com
HANA_PORT=443
HANA_USER=DBADMIN
HANA_PASSWORD=your_password

# Restricted App User (optional, for SAP HANA provisioning)
APP_USER=APP_USER
APP_PASSWORD=your_app_password

# LLM Configuration (optional — defaults to CarbonIQ Local Grounded Engine if omitted)
LLM_PROVIDER=gemini
LLM_API_KEY=your_api_key_here
LLM_MODEL=gemini-1.5-flash

# MLOps Configuration
MLFLOW_TRACKING_URI=./mlruns
```
> **Note:** If SAP HANA credentials are omitted or the HANA Cloud instance is stopped, `src/db.py` automatically creates and seeds `carbon_local.db` from the CSV files in the project root so the application, ML scripts, and tests run offline without extra setup.

### 3. Initialize SAP HANA Cloud Tables (Only Required for Live HANA Mode)
If using a fresh SAP HANA Cloud instance:
```powershell
python generate_data.py
python load_data.py
python calculate_emissions.py
python check_tables.py
python create_member2_tables.py
python create_app_user.py
python load_member2_data.py
python final_database_check.py
```

### 4. Run Machine Learning & MLOps Pipelines
```powershell
# Train and evaluate the 6-model time-series forecaster suite
python -m ml.forecaster

# Run missing-data ML estimator benchmarks (10%, 30%, 50% missingness)
python -m ml.estimator

# Run data quality validation and KS / Chi-Square drift detection
python -m mlops.drift_check

# Run full retraining pipeline, serialize .joblib model, and update model_registry.json
python -m mlops.retrain_pipeline
```

### 5. Launch the Web Application
```powershell
streamlit run app/streamlit_app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🧪 Testing & Benchmarks

Run the automated test suites and evaluation benchmarks from the repository root:

```powershell
# Run full pytest suite (tests/test_canopy_impact.py, test_conversational_agent.py, test_suite.py)
python -m pytest -q

# Run standard library unittest discovery
python -m unittest discover tests

# Run CI benchmark assertions (agent routing >= 90% accuracy + forecaster improvement > 0%)
python -m unittest evaluation.test_benchmarks

# Run detailed 50-question Agent Benchmark report
python -m evaluation.evaluate_agent

# Run detailed Multi-Model Forecaster Competition report
python -m evaluation.evaluate_forecaster

# Run live multi-turn conversational assistant demo
python run_assistant_demo.py
```

---

## 📚 Documentation & License

- **User Guide**: [`docs/user-guide/CarbonIQ_User_Guide.md`](docs/user-guide/CarbonIQ_User_Guide.md) and [`docs/user-guide/CarbonIQ_User_Guide.pdf`](docs/user-guide/CarbonIQ_User_Guide.pdf)
- **Reports & Architecture Visuals**: [`docs/CarbonWise_Technical_Report_and_User_Guide.pdf`](docs/CarbonWise_Technical_Report_and_User_Guide.pdf), [`docs/Project_Report_Carbon_Footprint_Tracker.pdf`](docs/Project_Report_Carbon_Footprint_Tracker.pdf), [`docs/figures/`](docs/figures/), and [`docs/user-guide/diagrams/`](docs/user-guide/diagrams/)
- **License**: Released under the [MIT License](LICENSE).

---

## 👥 Team Split & Division of Work

| Area | Member 1 (Priya R P) | Member 2 (Team Lead - Dhanushree V M) |
| :--- | :--- | :--- |
| **SAP HANA Cloud & Data** | Schema setup, synthetic data generation (`generate_data.py`), loading suppliers/shipments (`load_data.py`), table checks (`check_tables.py`). | `FORECASTS`, `ALTERNATIVES`, `CHAT_LOGS` DDL (`create_member2_tables.py`), restricted app user (`create_app_user.py`), alternatives loading (`load_member2_data.py`), DB abstraction & query layer (`src/db.py`, `src/query_functions.py`). |
| **Machine Learning** | Factor-based emission calculations (`calculate_emissions.py`, `validate_emissions.py`), missing-data gap estimator (`ml/estimator.py`). | Multi-model time-series forecaster (`ml/forecaster.py`), anomaly detector (`ml/anomaly_detector.py`), What-If simulator (`ml/what_if_simulator.py`). |
| **Agent & Tools** | Basic shipment, factor calculation, and gap-filling tools (`query_shipments`, `calculate_emissions`, `predict_missing_emissions`). | `CarbonAgent` core (`agent/agent.py`), intent/context/LLM/root-cause modules, 15 tools (`agent/agent_tools.py`), and `CARBON.CHAT_LOGS` auditing. |
| **Decision Support** | Emission totals and calculation validation. | TOPSIS multi-objective recommendations (`src/recommendations.py`), supplier intelligence (`src/supplier_intelligence.py`), goals/alerts/actions, ESG reporting, and Canopy 3D impact globe. |
| **MLOps & Monitoring** | Database verification scripts (`final_database_check.py`). | Drift & quality monitoring (`mlops/drift_check.py`, `mlops/data_quality.py`), retraining & registry (`mlops/retrain_pipeline.py`), GitHub Actions (`.github/workflows/`). |
| **Interface & Evaluation** | Dashboard KPIs, shipment views, and calculation integrity checks. | 13-view Streamlit UI (`app/streamlit_app.py`), forecaster & 50-question agent benchmarks (`evaluation/`), and automated test suites (`tests/`). |
