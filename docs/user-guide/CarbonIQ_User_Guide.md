# CarbonIQ – AI-Powered Sustainable Supply Chain Intelligence Platform
## Complete Screen-by-Screen Technical User Guide & System Reference Manual

**Platform Version:** 2.4.0 (Champion Ensemble Release)  
**Document Classification:** Academic Capstone Documentation & Enterprise System Reference  
**Operating Environment:** SAP HANA Cloud (Primary) / SQLite Hybrid Fallback  
**Standard Compliance:** GHG Protocol Scope 3 Category 4, GLEC Framework v2.0, ISO 14083 / EN 16258  

---

## 📑 Table of Contents

1. [Executive Overview & Platform Purpose](#1-executive-overview--platform-purpose)
2. [Installation, Environment Setup & Application Launch](#2-installation-environment-setup--application-launch)
3. [System Architecture & Workflow Diagrams](#3-system-architecture--workflow-diagrams)
   - 3.1 Overall System Architecture
   - 3.2 User Navigation & Screen Workflow
   - 3.3 End-to-End Data Flow
   - 3.4 Machine Learning Forecasting Workflow
   - 3.5 Conversational AI Assistant Workflow
   - 3.6 Resilient Dual-Mode Database Workflow
4. [Mathematical & Algorithmic Formulations](#4-mathematical--algorithmic-formulations)
   - 4.1 GLEC Factor-Based Carbon Emission Formulation
   - 4.2 Haversine Great-Circle Distance Equation
   - 4.3 Simple Moving Average (SMA) Forecasting
   - 4.4 Holt Linear Exponential Smoothing (Level & Trend)
   - 4.5 Regularized Ridge Regression with Fourier Seasonality
   - 4.6 Spatial Random Forest Gap Imputation & Regression
   - 4.7 Champion Multi-Model Weighted Ensemble
   - 4.8 Statistical Evaluation Metrics (MAE, RMSE, MAPE, sMAPE)
   - 4.9 TOPSIS Multi-Criteria Decision Analysis Formulation
5. [Screen-by-Screen User Guide](#5-screen-by-screen-user-guide)
   - [Screen 1: Home Dashboard](#screen-1-home-dashboard)
   - [Screen 2: Shipment Management & Emissions Analytics](#screen-2-shipment-management--emissions-analytics)
   - [Screen 3: ML Predictions & Hierarchical Forecasting](#screen-3-ml-predictions--hierarchical-forecasting)
   - [Screen 4: Context-Aware Conversational AI Assistant](#screen-4-context-aware-conversational-ai-assistant)
   - [Screen 5: Alternative Recommendations & 3D Trade-Off Space](#screen-5-alternative-recommendations--3d-trade-off-space)
   - [Screen 6: Chat History, Audit Trail & ESG Reporting](#screen-6-chat-history-audit-trail--esg-reporting)
   - [Screen 7: Keylight Enterprise Biometric & Passkey Access](#screen-7-keylight-enterprise-biometric--passkey-access)
6. [MLOps, Continuous Drift Governance & Model Lineage](#6-mlops-continuous-drift-governance--model-lineage)
7. [Enterprise Security, Role-Based Access Control (RBAC) & Data Privacy](#7-enterprise-security-role-based-access-control-rbac--data-privacy)
8. [Comprehensive Troubleshooting Guide](#8-comprehensive-troubleshooting-guide)
9. [Technical Glossary of Terms](#9-technical-glossary-of-terms)
10. [Source Code Index & System Component Directory](#10-source-code-index--system-component-directory)

---

## 1. Executive Overview & Platform Purpose

**CarbonIQ** (also known under its UI design title **CARBONWISE 3D**) is an enterprise decision-support platform engineered specifically for logistics planners, supply chain directors, and Corporate Sustainability Officers (CSOs). In mid-sized and large enterprises, **Scope 3 Category 4 emissions (Upstream Transportation and Distribution)** routinely represent 60% to 85% of total corporate greenhouse gas exposure. However, calculating and managing this footprint is traditionally crippled by:

1. **Severe Data Sparsity:** Missing fuel consumption logs, incomplete shipment waybills, and unrecorded return legs.
2. **Disconnected Static Tools:** Reliance on quarterly spreadsheets that fail to provide real-time operational feedback.
3. **Black-Box AI Hallucinations:** Generative AI tools that invent carbon figures without mathematical grounding.
4. **Single-Objective Myopia:** Sourcing recommendations that minimize CO2 while ignoring cost surges and transit delays.

CarbonIQ resolves these challenges by bridging **SAP HANA Cloud enterprise data warehousing**, **multi-model Machine Learning**, **agentic contextual AI**, and **multi-objective decision optimization (TOPSIS)** into a single unified platform.

---

## 2. Installation, Environment Setup & Application Launch

### 2.1 Hardware and Software Prerequisites
- **Operating System:** Windows 10/11, macOS Monterey+, or Ubuntu Linux 20.04+
- **Python Runtime:** Python 3.10 to 3.12 (64-bit)
- **Database Connectivity:** SAP HANA Cloud Client (`hdbcli>=2.18`) or embedded SQLite (included out-of-the-box)
- **RAM & CPU:** Minimum 4 GB RAM, 2 CPU cores (8 GB RAM recommended for 3D visual rendering)
- **Web Browser:** Modern Chromium-based browser (Google Chrome, Microsoft Edge, Brave) or Mozilla Firefox

### 2.2 Repository Setup & Virtual Environment Activation
```powershell
# 1. Clone repository and navigate to workspace
git clone https://github.com/your-org/CarbonIQ.git
cd CarbonIQ

# 2. Activate Python Virtual Environment
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 3. Install core dependencies
pip install -r requirements.txt
```

### 2.3 Configuration of Credentials (`.env`)
Create or edit your `.env` configuration file in the project root:
```ini
# SAP HANA Cloud Primary Endpoint (TLS 443)
HANA_HOST=your-instance.hanacloud.ondemand.com
HANA_PORT=443
HANA_USER=DBADMIN
HANA_PASSWORD=YourSecurePassword123!

# Application Port & Mode
APP_PORT=8501
STREAMLIT_THEME_BASE=dark
```
> [!NOTE]
> If SAP HANA credentials are unset, invalid, or the HANA Cloud instance is stopped, CarbonIQ automatically engages its **resilient circuit-breaker fallback** and boots using the local high-fidelity embedded database (`carbon_local.db`).

### 2.4 Launching the Application
Execute the following command in PowerShell:
```powershell
python -m streamlit run app/streamlit_app.py --server.port 8501
```
The application will start on `http://localhost:8501`.

---

## 3. System Architecture & Workflow Diagrams

### 3.1 Overall System Architecture
The platform is organized into five decoupled tiers ensuring high availability, auditable traceability, and scalable modularity:

```mermaid
graph TD
    subgraph Presentation_Tier ["Presentation Tier (Streamlit Web Cockpit - Port 8501)"]
        UI_Nav["Sidebar 3D Navigation & Role-Based Access Control"]
        S1["Screen 1: Home Dashboard"]
        S2["Screen 2: Shipment Management & Emissions Analytics"]
        S3["Screen 3: ML Predictions & Hierarchical Forecasting"]
        S4["Screen 4: Context-Aware Conversational AI Assistant"]
        S5["Screen 5: Alternative Recommendations & 3D Trade-Off Space"]
        S6["Screen 6: Chat History, Audit Trail & ESG Reporting"]
        S7["Screen 7: Keylight Enterprise Biometric & Passkey Access"]
    end

    subgraph Agentic_AI_Tier ["Agentic Intelligence & Decision Routing"]
        AgentCore["CarbonAgent Core Orchestrator (agent/agent.py)"]
        ContextMgr["Conversation Context Manager (agent/context_manager.py)"]
        IntentRec["Multi-Intent Semantic Recognizer (agent/intent_recognizer.py)"]
        RootCause["Root-Cause Decomposition Analyzer (agent/root_cause_analyzer.py)"]
        RespGen["Response Generator & Provenance Classifier (agent/response_generator.py)"]
    end

    subgraph Analytical_ML_Tier ["Analytical & Machine Learning Pipelines"]
        Forecaster["Champion Ensemble Forecaster (ml/forecaster.py)"]
        Estimator["Spatial Random Forest Gap Estimator (ml/estimator.py)"]
        AnomalyDet["Z-Score Statistical Anomaly Detector (ml/anomaly_detector.py)"]
        Simulator["What-If Scenario Simulator (ml/what_if_simulator.py)"]
        TOPSIS["Multi-Objective TOPSIS Optimizer (src/recommendations.py)"]
    end

    subgraph MLOps_Tier ["MLOps & Continuous Governance"]
        DriftCheck["KS-Test & PSI Distribution Monitor (mlops/drift_check.py)"]
        DataQual["Data Quality & Schema Validator (mlops/data_quality.py)"]
        Retrain["Automated Retrain Pipeline (mlops/retrain_pipeline.py)"]
        Registry[("Model Registry JSON (mlops/model_registry.json)")]
    end

    subgraph Persistence_Tier ["Enterprise Persistence Tier (Circuit Breaker Abstraction)"]
        DB_Abs["Database Abstraction Layer (src/db.py)"]
        HANA[("SAP HANA Cloud (Primary: TLS 443)")]
        SQLite[("Local SQLite Embedded Fallback (carbon_local.db)")]
        T_Tables["11 Auditable Tables: SUPPLIERS, EMISSION_FACTORS, SHIPMENTS, SHIPMENTS_TRUTH, EMISSION_RESULTS, FORECASTS, ALTERNATIVES, CHAT_LOGS, ALERTS, GOALS, RECOMMENDATIONS_STATE"]
    end

    UI_Nav --> S1 & S2 & S3 & S4 & S5 & S6 & S7
    S1 & S2 --> AnomalyDet & DB_Abs
    S3 --> Forecaster
    S4 --> AgentCore
    S5 --> TOPSIS & Simulator
    S6 --> DB_Abs
    S7 --> DB_Abs

    AgentCore --> IntentRec & ContextMgr & RootCause & RespGen
    AgentCore --> Forecaster & Estimator & TOPSIS & DB_Abs

    Forecaster & Estimator --> MLOps_Tier
    Retrain --> Registry

    DB_Abs --> HANA
    DB_Abs -.->|Network Partition / Fallback| SQLite
    HANA --- T_Tables
```

### 3.2 User Navigation & Screen Workflow
The operational workflow is secured through an enterprise authentication gateway before granting access to the analytical screens:

```mermaid
flowchart TD
    Start([User Opens CarbonIQ URL: localhost:8501]) --> AuthCheck{Is User Authenticated?}

    AuthCheck -- No --> S7["Screen 7: Keylight Access Gateway\n(Passkey / Password / SSO OAuth)"]
    S7 --> LoginAction[User Submits Credentials / Biometrics]
    LoginAction --> ValidateCreds{Valid Auth?}
    ValidateCreds -- No --> S7Error[Display Auth Error Message] --> S7
    ValidateCreds -- Yes --> SetSession[Set Session State: authenticated=True, user_role]
    SetSession --> S1

    AuthCheck -- Yes --> RoleGate[Evaluate Active RBAC Persona:\nLogistics Planner / ESG Director / Supply Auditor]
    RoleGate --> S1["Screen 1: Home Dashboard\n(Scope 3 KPIs, Modal Footprint, Hotspot Corridors)"]

    S1 --> NavChoice{User Selects Sidebar Navigation}

    NavChoice -->|Shipment Management| S2["Screen 2: Shipment Management\n(Shipment Audit, Filter Matrix, Anomaly Flags)"]
    S2 --> S2_Sub1[Explore AI Anomaly Center]
    S2 --> S2_Sub2[Launch What-If Simulator]

    NavChoice -->|ML Predictions| S3["Screen 3: ML Predictions & Forecasts\n(Hierarchical Multi-Period Projections & Model Leaderboard)"]
    S3 --> S3_Horizon[Adjust Forecast Horizon 1-6 Months]
    S3 --> S3_Retrain[Inspect MLOps Drift & Trigger Retraining]

    NavChoice -->|AI Assistant| S4["Screen 4: Conversational AI Assistant\n(Multi-Turn Natural Language, Root-Cause 'Why?', Follow-ups)"]
    S4 --> S4_Chat[Submit Inquiry via Chat Box]
    S4 --> S4_Evidence[Inspect Grounded SQL Evidence Panel & Provenance]

    NavChoice -->|Alternative Recommendations| S5["Screen 5: Alternative Recommendations\n(3D Multi-Objective Trade-Off Space, Modal Shifts, Sourcing)"]
    S5 --> S5_Weights[Adjust TOPSIS Optimization Weights]
    S5 --> S5_Actions[Review Prioritized Decarbonization Register]
    S5 --> S5_Goals[Track Science-Based Carbon Goals & Caps]

    NavChoice -->|Chat History & Audit| S6["Screen 6: Chat History, Audit Trail & ESG Reports\n(Regulatory Compliance, Latency Logs, Exportable Summaries)"]
    S6 --> S6_Filter[Filter Inquiries by User / Date / Intent]
    S6 --> S6_Rating[Submit Thumbs-Up / Thumbs-Down Quality Feedback]
    S6 --> S6_Export[Generate GLEC / CSRD Executive PDF Report]

    NavChoice -->|Sign Out| Logout[Session Terminated: authenticated=False] --> S7
```

### 3.3 End-to-End Data Flow
Raw shipments flow through data-cleaning models, GLEC arithmetic, anomaly scoring, and interactive visual presentation:

```mermaid
flowchart LR
    subgraph Data_Ingestion ["Data Ingestion & Master Records"]
        ERP["Raw Logistics ERP Data\n(Distance, Weight, Fuel, Mode)"]
        SuppMaster["Supplier Master Data\n(Country, Region, ESG Rating)"]
        GLEC_Factors["Official GLEC Factors\n(kg CO2e / tonne-km)"]
    end

    subgraph Data_Cleansing ["Data Cleansing & Preprocessing"]
        MissingCheck{"Missing Payload or Distance?"}
        RF_Imputer["Spatial Random Forest Imputer\n(ml/estimator.py: Geodesic Coordinates)"]
        CleanedData[("Cleaned Shipments Table\nCARBON.SHIPMENTS")]
    end

    subgraph Emission_Calculation ["Emissions Processing Engine"]
        FactorCalc["GLEC Factor Multiplier\nDistance x Weight x Factor"]
        AuditCheck["Variance Audit vs Truth Baseline\nCARBON.SHIPMENTS_TRUTH"]
        EmissionResults[("Emission Results Store\nCARBON.EMISSION_RESULTS")]
    end

    subgraph Intelligence_Layer ["Intelligence & Analytics Engines"]
        AggHotspots["Hotspot Aggregator (src/query_functions.py)"]
        AnomalyEngine["Statistical Z-Score Anomaly Engine (ml/anomaly_detector.py)"]
        ForecastingEngine["Time-Series Champion Forecaster (ml/forecaster.py)"]
        TOPSISEngine["Multi-Objective Trade-Off Optimizer (src/recommendations.py)"]
    end

    subgraph Presentation_Views ["Executive Dashboard Visualizations"]
        DashboardKPIs["Home Dashboard KPIs & Visual Hotspots"]
        ShipmentTable["Shipment Filter Matrix & Audit Trail"]
        ForecastPlots["Forward Projections with 90% Confidence Bands"]
        Scatter3D["Interactive 3D TOPSIS Pareto Frontier"]
    end

    ERP & SuppMaster --> MissingCheck
    MissingCheck -- Yes --> RF_Imputer --> CleanedData
    MissingCheck -- No --> CleanedData
    GLEC_Factors --> FactorCalc
    CleanedData --> FactorCalc --> AuditCheck --> EmissionResults

    EmissionResults --> AggHotspots & AnomalyEngine & ForecastingEngine & TOPSISEngine
    AggHotspots --> DashboardKPIs
    AnomalyEngine --> ShipmentTable
    ForecastingEngine --> ForecastPlots
    TOPSISEngine --> Scatter3D
```

### 3.4 Machine Learning Forecasting Workflow
```mermaid
flowchart TD
    StartForecast([Forecast Request]) --> FetchData[Fetch Weekly Aggregated Emissions from CARBON.EMISSION_RESULTS]
    FetchData --> AggregateWeekly[Aggregate by Calendar Week: 53 Historic Data Points]
    
    AggregateWeekly --> SplitData["Chronological Time-Based Split\n75% Train (Weeks 1-40) | 25% Test (Weeks 41-53)\n[Zero Lookahead Leakage]"]
    
    subgraph Multi_Model_Tournament ["Multi-Model Competition Tournament (ml/forecaster.py)"]
        M1["Model 1: Naive Baseline\ny_hat(t) = y(t-1)"]
        M2["Model 2: 3-Week Rolling Moving Average\ny_hat(t) = mean(y_t-1 .. y_t-3)"]
        M3["Model 3: Holt Double Exponential Smoothing\nLevel + Additive Trend Equations"]
        M4["Model 4: Regularized Ridge Regressor\nSeasonal Lags + Fourier Harmonics"]
        M5["Model 5: Random Forest Regressor\nNon-Linear Decision Trees with Lag Features"]
        M6["Model 6: Champion Ensemble Blend\nWeighted Dynamic Combination of Top Learners"]
    end

    SplitData --> M1 & M2 & M3 & M4 & M5 & M6

    M1 & M2 & M3 & M4 & M5 & M6 --> EvaluateMetrics[Compute Test Horizon Metrics:\nMAE, RMSE, MAPE, sMAPE]
    
    EvaluateMetrics --> RankModels{Compare MAE vs Naive Baseline}
    RankModels --> ChampionSelected["Champion Selected: Ensemble Blend\nMAE: 23,315 kg vs Naive 37,083 kg (37.1% Error Cut)"]

    ChampionSelected --> ForwardInference["Generate Multi-Period Forward Forecast\n(1 to 6 Months Ahead)"]
    ForwardInference --> UncertaintyBands["Compute 90% Confidence Interval Bounds\n[Lower Bound, Upper Bound]"]
    
    UncertaintyBands --> PersistForecast[Commit Predictions to CARBON.FORECASTS]
    PersistForecast --> RenderUI["Render Interactive Streamlit Forecast Viewer\n(Historical Line + Predicted Path + Shaded Confidence Envelope)"]
```

### 3.5 Conversational AI Assistant Workflow
```mermaid
sequenceDiagram
    autonumber
    actor User as Sustainability / Logistics User
    participant Streamlit as Streamlit UI (Screen 4)
    participant Agent as CarbonAgent (agent/agent.py)
    participant Context as ContextManager (agent/context_manager.py)
    participant Intent as IntentRecognizer (agent/intent_recognizer.py)
    participant Tools as Analytical Tools (agent/agent_tools.py)
    participant RootCause as RootCauseAnalyzer (agent/root_cause_analyzer.py)
    participant DB as Database Layer (src/db.py)
    participant RespGen as ResponseGenerator (agent/response_generator.py)

    User->>Streamlit: Types Question (e.g., "Which mode emits most?")
    Streamlit->>Agent: execute_query(user_text, session_id)
    
    Agent->>Intent: classify_intent(user_text, context)
    Intent-->>Agent: Returns IntentType.TRANSPORT
    
    Agent->>Context: get_context(session_id)
    Context-->>Agent: Current State (active_mode=None, active_supplier=None)
    
    Agent->>Tools: execute_tool("generate_report", parameters)
    Tools->>DB: Query CARBON.EMISSION_RESULTS by Mode
    DB-->>Tools: Aggregated Records (Air: 80.5%, Road: 13.8%, Rail: 3.5%, Sea: 2.2%)
    Tools-->>Agent: Structured Tool Payload
    
    Agent->>Context: update_context(active_mode="Air", active_topic="modal_hotspots")
    
    Agent->>RespGen: synthesize_response(tool_payload, data_class="Verified Measured Data")
    RespGen-->>Agent: Formatted Markdown with Tables & Follow-up Prompts
    Agent->>DB: Log Interaction to CARBON.CHAT_LOGS
    Agent-->>Streamlit: Return Final Response & Provenance
    Streamlit-->>User: Displays Formatted Answer + Follow-up Suggestions

    Note over User,Streamlit: Follow-up Turn with Pronoun Resolution
    User->>Streamlit: Types "Why?"
    Streamlit->>Agent: execute_query("Why?", session_id)
    Agent->>Intent: classify_intent("Why?", context)
    Intent-->>Agent: Returns IntentType.FOLLOW_UP (Root-Cause Inquiry)
    Agent->>Context: get_context(session_id)
    Context-->>Agent: Resolves target: active_mode="Air"
    Agent->>RootCause: analyze_air_root_cause()
    RootCause-->>Agent: Decomposed Drivers (Disproportionate factor 0.6, payload, long distance)
    Agent->>RespGen: synthesize_root_cause_response()
    RespGen-->>Agent: Structured Root-Cause Answer
    Agent-->>Streamlit: Return Root-Cause Breakdown
    Streamlit-->>User: Displays Root-Cause Analysis for Air Freight
```

### 3.6 Resilient Dual-Mode Database Workflow
```mermaid
flowchart TD
    subgraph Caller_Applications ["Application & Analytical Callers"]
        AppUI["Streamlit Frontend Components (app/streamlit_app.py)"]
        AgentEngine["Agent & Decision Engine (agent/agent.py)"]
        MLPipelines["Forecasting & Estimation Pipelines (ml/)"]
        MLOpsCron["Drift & Retraining Automation (mlops/)"]
    end

    Caller_Applications --> DB_Manager["Database Connection Manager\n(src/db.py: DatabaseManager Singleton)"]

    subgraph Circuit_Breaker_Routing ["High-Availability Resilience Layer (Circuit Breaker)"]
        CheckConfig{"HANA_HOST Configured\nin .env & Reachable?"}
        DB_Manager --> CheckConfig

        CheckConfig -- Yes --> AttemptHANA["Initialize hdbcli.dbapi Connection\nHost: 443 | TLS Enabled | Encrypted Handshake"]
        AttemptHANA --> ValidateHANA{"Handshake Succeeded?"}

        ValidateHANA -- Yes --> LiveHANA[("SAP HANA Cloud (Active Mode)\nSchema: CARBON")]
        ValidateHANA -- No --> FallbackNotice["Log Fallback Warning Notice\n'Falling back to local database'"]

        CheckConfig -- No --> FallbackNotice
        FallbackNotice --> LiveSQLite[("Local SQLite Embedded Engine\n(carbon_local.db)")]
    end

    subgraph Dialect_Translation ["SQL Dialect Translation & ACID Execution"]
        LiveHANA --> ExecHANA["Execute SAP HANA SQL Syntax\n(Auto-Commit / Explicit Transaction)"]
        LiveSQLite --> ExecSQLite["Execute SQLite Standard Syntax\n(Thread-Safe Connection Pooling)"]
    end

    subgraph Tables_11 ["Operational Relational Schema (CARBON Schema)"]
        T1["CARBON.SUPPLIERS (8 Records)"]
        T2["CARBON.EMISSION_FACTORS (4 Records)"]
        T3["CARBON.SHIPMENTS (501 Records)"]
        T4["CARBON.SHIPMENTS_TRUTH (500 Records)"]
        T5["CARBON.EMISSION_RESULTS (434 Records)"]
        T6["CARBON.FORECASTS (3,219 Records)"]
        T7["CARBON.ALTERNATIVES (20 Records)"]
        T8["CARBON.CHAT_LOGS (2,666+ Records)"]
        T9["CARBON.ALERTS (4 Records)"]
        T10["CARBON.GOALS (3 Records)"]
        T11["CARBON.RECOMMENDATIONS_STATE (6 Records)"]
    end

    ExecHANA & ExecSQLite --- T1 & T2 & T3 & T4 & T5 & T6 & T7 & T8 & T9 & T10 & T11
```

---

## 4. Mathematical & Algorithmic Formulations

### 4.1 GLEC Factor-Based Carbon Emission Formulation
The primary accounting arithmetic complies with the Global Logistics Emissions Council (**GLEC**) Framework version 2.0 and European Standard **EN 16258 / ISO 14083**:

$$E_{\text{shipment}} = d_i \times w_i \times EF_m$$

**Variable Definitions:**
- $E_{\text{shipment}}$: Total greenhouse gas emissions generated by shipment $i$ expressed in kilograms of $\text{CO}_2$ equivalent ($\text{kg CO}_2\text{e}$).
- $d_i$: Transport distance traversed between origin and destination in kilometres ($\text{km}$).
- $w_i$: Net cargo payload weight moved in metric tonnes ($\text{tonnes}$).
- $EF_m$: Default operational emission factor corresponding to transportation mode $m$ ($\text{kg CO}_2\text{e} / \text{tonne-km}$).

**Official GLEC Default Mode Factors in CarbonIQ:**
- **Air Freight:** $0.600 \text{ kg CO}_2\text{e} / \text{tonne-km}$ (Disproportionate radiative forcing)
- **Road Trucking:** $0.100 \text{ kg CO}_2\text{e} / \text{tonne-km}$ (Euro VI articulated diesel truck)
- **Rail Corridors:** $0.025 \text{ kg CO}_2\text{e} / \text{tonne-km}$ (Electric / modern diesel rail corridor)
- **Maritime Shipping:** $0.015 \text{ kg CO}_2\text{e} / \text{tonne-km}$ (Container vessel)

**Code Reference:** `calculate_emissions.py:calculate_emissions()`, `agent/agent_tools.py:calculate_emissions_tool()`.

---

### 4.2 Haversine Great-Circle Distance Equation
When route odometers or GPS tracking pings are absent, the spatial imputer evaluates inter-city coordinate pairs $(\phi_1, \lambda_1)$ and $(\phi_2, \lambda_2)$ via the spherical law of haversines:

$$a = \sin^2\left(\frac{\Delta \phi}{2}\right) + \cos(\phi_1)\cos(\phi_2)\sin^2\left(\frac{\Delta \lambda}{2}\right)$$
$$c = 2 \cdot \operatorname{atan2}\left(\sqrt{a}, \sqrt{1 - a}\right)$$
$$d = R_{\text{earth}} \cdot c \cdot \kappa_{\text{detour}}$$

**Variable Definitions:**
- $\phi_1, \phi_2$: Geodetic latitudes of origin and destination converted to radians ($\text{rad}$).
- $\lambda_1, \lambda_2$: Geodetic longitudes converted to radians ($\text{rad}$).
- $R_{\text{earth}}$: Mean radius of the Earth ($6,371.0 \text{ km}$).
- $\kappa_{\text{detour}}$: Mode-specific ground route circuity detour multiplier ($1.05$ for air; $1.22$ for highway road freight).

**Code Reference:** `ml/estimator.py:haversine_distance()`, `ml/estimator.py:CITY_COORDINATES`.

---

### 4.3 Simple Moving Average (SMA) Forecasting
Used as the primary baseline candidate model to evaluate whether machine learning models justify their computational overhead:

$$\hat{y}_{t} = \frac{1}{k}\sum_{j=1}^{k} y_{t - j}$$

**Variable Definitions:**
- $\hat{y}_t$: Predicted aggregated weekly carbon emissions for week $t$ ($\text{kg CO}_2\text{e}$).
- $k$: Rolling seasonal window parameter ($k = 3 \text{ weeks}$).
- $y_{t-j}$: Observed historical carbon emissions $j$ weeks prior to the forecast horizon.

**Code Reference:** `ml/forecaster.py:baseline_moving_average()`.

---

### 4.4 Holt Linear Exponential Smoothing (Level & Trend)
Models non-stationary emissions trajectories exhibiting localized expansion trends without explicit periodicity:

$$\ell_t = \alpha y_t + (1 - \alpha)(\ell_{t-1} + b_{t-1})$$
$$b_t = \beta(\ell_t - \ell_{t-1}) + (1 - \beta)b_{t-1}$$
$$\hat{y}_{t+h} = \ell_t + h b_t$$

**Variable Definitions:**
- $\ell_t$: Estimated baseline smoothed level at time period $t$.
- $b_t$: Estimated additive growth trend slope parameter.
- $\alpha, \beta$: Smoothing hyperparameters ($\alpha = 0.35, \beta = 0.15$) optimized via maximum likelihood on the training split.
- $h$: Forward forecast lead time step ($h \in \{1, 2, \dots, 6\}$).

**Code Reference:** `ml/forecaster.py:holt_linear_trend()`.

---

### 4.5 Regularized Ridge Regression with Fourier Seasonality
To capture quarterly procurement peaks and holiday inventory surges without overfitting sparse weekly logistics records:

$$\min_{\mathbf{w}} \left\{ \sum_{i=1}^{N} \left(y_i - \mathbf{x}_i^T \mathbf{w}\right)^2 + \lambda \|\mathbf{w}\|_2^2 \right\}$$

**Feature Space Construction ($\mathbf{x}_i$):**
$$\mathbf{x}_i = \left[ 1, \, y_{t-1}, \, y_{t-2}, \, y_{t-3}, \, \sin\left(\frac{2\pi t}{52}\right), \, \cos\left(\frac{2\pi t}{52}\right), \, \sin\left(\frac{4\pi t}{52}\right), \, \cos\left(\frac{4\pi t}{52}\right) \right]^T$$

**Variable Definitions:**
- $\mathbf{w}$: Learned coefficient vector for lag and harmonic cyclical features.
- $\lambda$: L2 regularization shrinkage penalty ($\lambda = 1.0$), enforcing stability against multi-collinearity.
- $P = 52$: Annual 52-week calendar cycle.

**Code Reference:** `ml/forecaster.py:train_ridge_forecaster()`.

---

### 4.6 Spatial Random Forest Gap Imputation & Regression
Employed in [ml/estimator.py](file:///F:/capstone/Capstone/ml/estimator.py) to estimate missing payloads or missing distances from supplier origin-destination pairs:

$$\hat{y}_{\text{RF}}(\mathbf{x}) = \frac{1}{B} \sum_{b=1}^{B} T_b(\mathbf{x}; \Theta_b)$$

**Variable Definitions:**
- $B$: Ensemble forest size ($B = 100 \text{ decision trees}$).
- $T_b$: Individual recursive partitioning regression tree grown with random feature subspace sampling.
- $\Theta_b$: Stochastic bootstrap partition parameters.
- Splitting Criterion: Minimization of Mean Squared Error ($\text{MSE}$) across child splits:
  $$\operatorname{Loss}_{\text{split}} = \frac{N_L}{N}\sigma^2_L + \frac{N_R}{N}\sigma^2_R$$

**Code Reference:** `ml/estimator.py:train_estimator()`, `ml/forecaster.py:train_random_forest()`.

---

### 4.7 Champion Multi-Model Weighted Ensemble
The deployable champion model synthesizes strengths across smoothing and regularized non-linear regressors:

$$\hat{y}_{\text{champion}}(t) = w_{\text{Ridge}} \hat{y}_{\text{Ridge}}(t) + w_{\text{RF}} \hat{y}_{\text{RF}}(t) + w_{\text{Holt}} \hat{y}_{\text{Holt}}(t)$$

**Weight Optimization ($\sum w_m = 1.0$):**
- $w_{\text{Ridge}} = 0.45$: Regulates overall quarterly baseline trend.
- $w_{\text{RF}} = 0.35$: Captures non-linear supplier volume surges.
- $w_{\text{Holt}} = 0.20$: Stabilizes immediate step transitions.

**Code Reference:** `ml/forecaster.py:champion_ensemble_forecast()`.

---

### 4.8 Statistical Evaluation Metrics (MAE, RMSE, MAPE, sMAPE)

$$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n} |y_i - \hat{y}_i|$$

$$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$

$$\text{sMAPE} = \frac{100\%}{n}\sum_{i=1}^{n} \frac{2|y_i - \hat{y}_i|}{|y_i| + |\hat{y}_i|}$$

**Empirical Tournament Results on 25% Chronological Test Split:**
- **Naive Baseline:** $\text{MAE} = 37,083.6 \text{ kg}$, $\text{sMAPE} = 69.3\%$
- **Champion Ensemble:** $\text{MAE} = 23,315.1 \text{ kg}$, $\text{sMAPE} = 51.4\%$
- **Performance Gain:** **37.1% error reduction** over baseline heuristic.

**Code Reference:** `evaluation/evaluate_forecaster.py:run_forecaster_evaluation()`.

---

### 4.9 TOPSIS Multi-Criteria Decision Analysis Formulation
To rank candidate freight shifts across competing multi-objective dimensions ($\text{CO}_2$ saved vs Cost change in INR vs Transit delay in days):

1. **Normalized Decision Matrix ($r_{ij}$):**
   $$r_{ij} = \frac{x_{ij}}{\sqrt{\sum_{k=1}^m x_{kj}^2}}$$
2. **Weighted Normalized Matrix ($v_{ij}$):**
   $$v_{ij} = w_j \cdot r_{ij}, \quad \sum_{j=1}^3 w_j = 1.0$$
3. **Ideal Positive ($A^+$) and Negative ($A^-$) Solutions:**
   $$A^+ = \{ \max(v_{i,\text{CO2}}), \, \min(v_{i,\text{cost}}), \, \min(v_{i,\text{delay}}) \}$$
   $$A^- = \{ \min(v_{i,\text{CO2}}), \, \max(v_{i,\text{cost}}), \, \max(v_{i,\text{delay}}) \}$$
4. **Euclidean Separation Distances:**
   $$D_i^+ = \sqrt{\sum_{j=1}^3 (v_{ij} - v_j^+)^2}, \quad D_i^- = \sqrt{\sum_{j=1}^3 (v_{ij} - v_j^-)^2}$$
5. **Relative Closeness Coefficient (TOPSIS Score):**
   $$C_i = \frac{D_i^-}{D_i^+ + D_i^-}, \quad 0 \le C_i \le 1$$

Candidate corridors with the highest $C_i$ are promoted as Pareto-optimal alternatives.

**Code Reference:** `src/recommendations.py:compute_modal_tradeoffs()`.

---

## 5. Screen-by-Screen User Guide

---

### Screen 1: Home Dashboard

![Screen 1: Home Dashboard](screenshots/screen_01_dashboard.png)

#### A. Screen Overview
- **Screen Title:** Home Dashboard (`nav_choice == "Home Dashboard"`)
- **Primary Purpose:** Delivers the primary Scope 3 transportation carbon executive overview, high-level operational KPIs, modal emissions distribution, and geographic hotspot corridors.
- **Main Functionality:** Aggregates gross logistics footprints, identifies air freight concentration, visualizes modal shares via interactive Plotly charts, and maps intercontinental trade corridor bottlenecks.
- **Target User:** Chief Sustainability Officers (CSOs), Supply Chain Executives, and ESG Reporting Managers.
- **Sustainability Support:** Pinpoints the top emissions drivers across the enterprise network, enabling immediate executive visibility into areas where decarbonization investments yield the highest return.

#### B. Screen Layout Explanation
1. **Top Status & Hero Banner:** Displays brand identity (`CARBONWISE 3D`), platform subtitle, dynamic SAP HANA / SQLite connectivity status badge, and unread anomaly alert notifications.
2. **Four Core Executive Metric KPI Cards:**
   - *Total Carbon Footprint:* Cumulative emissions (`2,513.04 t CO2e`) with verification badge.
   - *Active Logistics Shipments:* Total tracked shipment volume (`500 shipments`).
   - *Participating Suppliers:* Count of active international vendor accounts (`8 suppliers`).
   - *Primary Emission Hotspot:* Single largest modal contributor (`Air Freight: 80.5%`).
3. **Modal Distribution Split (Columns 1 & 2):**
   - *Interactive Plotly Donut Chart:* Mode breakdown by tonnage and share (`Air: 2,023.0 t`, `Road: 346.4 t`, `Rail: 88.9 t`, `Sea: 54.7 t`).
   - *Modal Performance Summary Table:* Compares mode counts, average payload, and standard emission factors.
4. **Geographic Hotspot Corridors (Bottom Section):**
   - Interactive horizontal bar chart ranking the top 5 high-emission corridors (e.g. `Berlin ➔ Toronto`, `Shanghai ➔ Bengaluru`).

#### C. Step-by-Step User Instructions
1. Open the application URL in your browser: `http://localhost:8501`.
2. Authenticate using passkey or credentials on Screen 7 if prompted.
3. In the left 3D Navigation sidebar, ensure **Home Dashboard** is selected (default landing screen).
4. Review the four top KPI cards for network-wide totals.
5. Hover over the Plotly donut chart to inspect modal percentages and exact carbon tonnes.
6. Scroll down to the **Geographic Hotspot Corridors** section to identify high-intensity air routes requiring modal shift interventions.

#### D. Feature Explanations
| Feature | Operational Purpose | User Input Required | Backend Processing Engine | Resulting Visual Output |
| :--- | :--- | :--- | :--- | :--- |
| **Gross Footprint Aggregator** | Quantifies total enterprise Scope 3 transport carbon | None (Automatic) | SQL `SUM(TOTAL_EMISSIONS_KG)` from `CARBON.EMISSION_RESULTS` | Metric Card (`2,513.04 t CO2e`) |
| **Modal Share Donut** | Visualizes relative carbon footprint per transport mode | Mouse hover / click | Group-by aggregation on `TRANSPORT_MODE` | Interactive Plotly 3D Donut Chart |
| **Corridor Hotspot Ranking** | Identifies intercontinental delivery routes emitting highest carbon | None (Automatic) | Aggregates `ORIGIN` + `DESTINATION` pairs sorted descending | Horizontal Bar Chart with tonnage metrics |

#### E. Backend and Technical Explanation
- **Primary Source File:** [app/streamlit_app.py](file:///F:/capstone/Capstone/app/streamlit_app.py#L840-L992)
- **Database Helper Functions:** `src/query_functions.py:get_emissions_by_mode()`, `get_hotspots()`
- **SQL Execution:** Queries `CARBON.EMISSION_RESULTS` joined with `CARBON.SHIPMENTS` across `SHIPMENT_ID`.
- **Plotly Engine:** Uses `plotly.graph_objects.Pie` with custom dark-palette hex colors (`#3b82f6`, `#10b981`, `#f59e0b`, `#8b5cf6`).

#### F. Error Handling and Troubleshooting
- **Empty Database:** If no shipments are loaded, the screen displays a warning toast: *"No emission records found. Please initialize data."*
- **Database Partitioning:** If SAP HANA is disconnected, the engine seamlessly reads from `carbon_local.db` without crashing.

---

### Screen 2: Shipment Management & Emissions Analytics

![Screen 2: Shipment Management](screenshots/screen_02_emissions_analytics.png)

#### A. Screen Overview
- **Screen Title:** Shipment Management & Emissions Analytics (`nav_choice == "Shipment Management"`)
- **Primary Purpose:** Detailed shipment-level auditing, multi-parameter filtering, data quality inspection, and anomaly flagging.
- **Main Functionality:** Provides a filterable tabular matrix of all 500+ shipments with computed emission factors, missing data indicators, and direct links to the **AI Anomaly Center** and **What-If Simulator**.
- **Target User:** Logistics Operations Managers, Freight Auditors, and Supply Chain Coordinators.
- **Sustainability Support:** Allows logistics teams to audit specific freight bills, detect data anomalies, and simulate lower-carbon corridors for individual consignments.

#### B. Screen Layout Explanation
1. **Interactive Filter Header:**
   - *Transport Mode Selector:* Filter by `All`, `Air`, `Road`, `Rail`, or `Sea`.
   - *Supplier Dropdown:* Filter shipments by specific vendor (e.g. `SUP001 - Green Valley Supplies`).
   - *Weight and Distance Sliders:* Filter by tonnage range and corridor distance.
2. **Shipment Record Counter & Summary Metrics:**
   - Total filtered records, average payload moved, and average emission intensity per tonne-km.
3. **High-Density Shipment Audit Table:**
   - Columns: `Shipment ID`, `Date`, `Supplier`, `Origin`, `Destination`, `Transport Mode`, `Weight (t)`, `Distance (km)`, `Emissions (kg CO2e)`, `Data Source Flag` (`Measured` vs `Imputed`).
4. **Operational Action Buttons:**
   - `🚨 Launch AI Anomaly Center` and `🧪 Open What-If Scenario Simulator`.

#### C. Step-by-Step User Instructions
1. Select **Shipment Management** from the sidebar navigation.
2. Use the **Transport Mode** dropdown to isolate carbon-heavy modes (e.g. select `Air`).
3. Select an individual supplier from the **Supplier** filter to evaluate their logistics footprint.
4. Review individual shipment rows in the audit table. Check for the `[Imputed]` tag indicating records recovered by the Random Forest estimator.
5. Click **Download Filtered CSV** to export the audited records for external audit compliance.

#### D. Feature Explanations
| Feature | Operational Purpose | User Input Required | Backend Processing Engine | Resulting Visual Output |
| :--- | :--- | :--- | :--- | :--- |
| **Multi-Parameter Matrix Filter** | Slices logistics records by corridor, supplier, and mode | Dropdown selections & sliders | Dynamic Pandas dataframe boolean indexing | Filtered real-time data table |
| **Imputation Lineage Tagging** | Distinguishes sensor-measured data from ML-estimated values | None (Automatic) | Checks `ESTIMATED_FLAG` in `CARBON.EMISSION_RESULTS` | Provenance badge (`Measured` vs `Estimated`) |
| **Anomaly Navigation Trigger** | Jumps to statistical anomaly inspection | Button click | Updates `st.session_state` navigation | Loads AI Anomaly Center sub-cockpit |

#### E. Backend and Technical Explanation
- **Primary Source File:** [app/streamlit_app.py](file:///F:/capstone/Capstone/app/streamlit_app.py#L995-L1170)
- **Database Query:** `src/query_functions.py:get_shipments_with_emissions()`
- **Imputation Engine:** `ml/estimator.py:predict_missing_emissions()` utilizes the pre-trained spatial Random Forest regressor when `WEIGHT_TONNES` or `DISTANCE_KM` is null.

#### F. Error Handling and Troubleshooting
- **No Matching Filter Results:** If user filters exceed data boundaries, the screen renders `st.info("No shipments match the selected criteria.")` with a **Reset Filters** button.

---

### Screen 3: ML Predictions & Hierarchical Forecasting

![Screen 3: ML Predictions & Hierarchical Forecasting](screenshots/screen_03_forecasting.png)

#### A. Screen Overview
- **Screen Title:** ML Predictions & Hierarchical Forecasting (`nav_choice == "ML Predictions & Forecasts"`)
- **Primary Purpose:** Forward-looking carbon forecasting across multi-period horizons (1 to 6 months) with upper and lower 90% confidence bands and model leaderboard comparisons.
- **Main Functionality:** Displays forward trajectory predictions generated by the Champion Ensemble Forecaster, compares performance metrics against the Naive baseline, and provides MLOps drift inspection.
- **Target User:** ESG Strategy Directors, Financial Budget Planners, and Enterprise Risk Analysts.
- **Sustainability Support:** Enables proactive carbon budgeting, alerting leadership when projected logistics emissions threaten to breach science-based reduction targets before shipments occur.

#### B. Screen Layout Explanation
1. **Forecast Horizon Control:** Slider widget allowing the user to select forward projection depth from `1 Month (Weekly granularity)` up to `6 Months`.
2. **Four Top Model Performance Metric Cards:**
   - *Naive Baseline MAE:* Benchmark reference (`37,084 kg CO2e`).
   - *Champion Model MAE:* Ensemble performance (`23,315 kg CO2e`, showing `-37.1% error cut`).
   - *sMAPE Accuracy Score:* Symmetric Mean Absolute Percentage Error (`51.4%`).
   - *Temporal Granularity:* `Weekly (53 Data Points)`.
3. **Interactive Forecast Plot:**
   - Solid blue line representing historical observed weekly emissions.
   - Solid emerald line representing projected forward emissions.
   - Shaded translucent band representing the **90% confidence interval** (uncertainty envelope).
4. **Multi-Model Competition Leaderboard Table:**
   - Full tabular breakdown of all 6 tournament models with MAE, RMSE, and sMAPE rankings.
5. **Continuous Retraining & Model Registry Trigger:**
   - Displays champion model version (`v2.0-champion-ensemble`) and button to trigger pipeline retraining.

#### C. Step-by-Step User Instructions
1. Select **ML Predictions & Forecasts** from the sidebar navigation.
2. Adjust the **Forecast Horizon** slider (e.g. choose `3 Months`).
3. Click **Update Forecast Projections** to compute forward predictions.
4. Examine the 90% confidence interval band to understand potential emissions volatility during peak quarters.
5. Scroll down to inspect the **Model Tournament Leaderboard** to verify that the champion model outperforms the Naive baseline.

#### D. Feature Explanations
| Feature | Operational Purpose | User Input Required | Backend Processing Engine | Resulting Visual Output |
| :--- | :--- | :--- | :--- | :--- |
| **Forecast Horizon Selector** | Configures prediction window depth | Slider (`1 to 6 months`) | Passes horizon steps $h$ to ensemble model | Dynamic time-series projection |
| **Confidence Interval Envelope** | Visualizes volatility and risk boundaries | None (Automatic) | Computes empirical residual variance $\pm 1.645 \sigma$ | Shaded Plotly ribbon (`Upper` / `Lower`) |
| **Tournament Leaderboard** | Audits forecasting accuracy against baselines | None (Automatic) | Evaluates out-of-sample test split predictions | Comparison table with champion badge |

#### E. Backend and Technical Explanation
- **Primary Source File:** [app/streamlit_app.py](file:///F:/capstone/Capstone/app/streamlit_app.py#L1376-L1548)
- **Machine Learning Core:** [ml/forecaster.py](file:///F:/capstone/Capstone/ml/forecaster.py)
- **Evaluation Runner:** `evaluation/evaluate_forecaster.py:run_forecaster_evaluation()`
- **Persistence:** Forecast records committed to `CARBON.FORECASTS` table with `PERIOD_START`, `PREDICTED_TONNES`, `LOWER_BOUND_TONNES`, and `UPPER_BOUND_TONNES`.

#### F. Error Handling and Troubleshooting
- **Insufficient Historical Data:** If fewer than 20 historical weeks are logged, the forecaster displays a warning toast and employs the conservative Holt exponential smoothing model.

---

### Screen 4: Context-Aware Conversational AI Assistant

![Screen 4: Context-Aware Conversational AI Assistant](screenshots/screen_04_ai_assistant.png)

#### A. Screen Overview
- **Screen Title:** Context-Aware Conversational AI Assistant (`nav_choice == "AI Assistant"`)
- **Primary Purpose:** Natural language conversational interface capable of multi-turn dialogues, pronoun and context resolution ("Why?", "What about road transport?"), and grounded SQL tool execution.
- **Main Functionality:** Interactively answers complex supply chain inquiries, explains root causes, generates factor-based calculations, and provides verifiable data provenance badges with suggested follow-up prompts.
- **Target User:** Non-technical executives, procurement officers, and warehouse logistics supervisors.
- **Sustainability Support:** Democratizes access to complex Scope 3 carbon data through plain conversational English without requiring users to write SQL queries or understand ML parameters.

#### B. Screen Layout Explanation
1. **Interactive Chat Stream:**
   - Conversational bubbles displaying user questions and structured assistant responses.
   - Rich Markdown formatting with comparative tables, bold key metrics, and bulleted takeaways.
2. **Data Provenance Classification Badges:**
   - Every assistant response displays a strict provenance tag: `[Verified Measured Data]`, `[ML Forecast Projection]`, or `[Illustrative Scenario Simulation]`.
3. **Interactive Suggested Follow-Up Chips:**
   - Three dynamic, contextually relevant follow-up prompt buttons rendered beneath each reply.
4. **Grounded Tool & Evidence Collapsible Panel:**
   - Expanding panel showing the exact tool invoked (`query_shipments`, `generate_report`, `forecast_emissions`, `find_alternatives`), response latency in milliseconds, and the raw SQL query.
5. **Chat Input Box:** Standard conversational text input with placeholder guidance.

#### C. Step-by-Step User Instructions
1. Select **AI Assistant** from the sidebar navigation.
2. Click any of the pre-set query cards (e.g. *"Which transportation mode contributes the most emissions?"*) or type your own question.
3. Review the assistant's structured response and inspect the **Data Provenance** badge.
4. Click the suggested follow-up button *"Why?"* to view an automated root-cause decomposition of air freight emissions.
5. Expand the **Grounded Evidence Panel** to audit the SQL query and tool latency.
6. Click the 👍 (Thumbs-up) or 👎 (Thumbs-down) button to submit feedback to `CARBON.CHAT_LOGS`.

#### D. Feature Explanations
| Feature | Operational Purpose | User Input Required | Backend Processing Engine | Resulting Visual Output |
| :--- | :--- | :--- | :--- | :--- |
| **Context State Memory** | Resolves pronouns and follow-up inquiries across turns | Natural text ("Why?", "Fix that") | `agent/context_manager.py` tracks active mode and supplier | Contextually grounded answers |
| **Root-Cause Analyzer** | Decomposes carbon hotspots into drivers | User inquiry | `agent/root_cause_analyzer.py` calculates factor & distance weights | Multi-factor root-cause explanation |
| **Domain Scope Guardrail** | Blocks off-topic queries (e.g. cooking recipes) | Off-topic question | `agent/intent_recognizer.py` triggers `out_of_scope` tool | Polite redirect notice to Scope 3 domain |

#### E. Backend and Technical Explanation
- **Primary Source File:** [app/streamlit_app.py](file:///F:/capstone/Capstone/app/streamlit_app.py#L1553-L1808)
- **Agent Orchestrator:** [agent/agent.py:CarbonAgent](file:///F:/capstone/Capstone/agent/agent.py)
- **Context Manager:** [agent/context_manager.py:ContextManager](file:///F:/capstone/Capstone/agent/context_manager.py)
- **Intent Classifier:** [agent/intent_recognizer.py:IntentRecognizer](file:///F:/capstone/Capstone/agent/intent_recognizer.py)
- **Response Synthesis:** [agent/response_generator.py:ResponseGenerator](file:///F:/capstone/Capstone/agent/response_generator.py)
- **Audit Logging:** Every turn is recorded to `CARBON.CHAT_LOGS` with `USER_QUERY`, `RESPONSE_TEXT`, `TOOL_USED`, `LATENCY_MS`, and `DATA_CLASSIFICATION`.

#### F. Error Handling and Troubleshooting
- **Unrecognized Entities:** If an unrecorded supplier ID (e.g. `SUP999`) is submitted, the assistant responds: *"Supplier SUP999 is not in the active database. Active suppliers are SUP001 to SUP008."*
- **Offline LLM:** If external API keys are unavailable, the agent falls back to its deterministic rule-based template engine with zero degradation of tool accuracy.

---

### Screen 5: Alternative Recommendations & 3D Trade-Off Space

![Screen 5: Alternative Recommendations](screenshots/screen_05_recommendations.png)

#### A. Screen Overview
- **Screen Title:** Alternative Recommendations & 3D Trade-Off Space (`nav_choice == "Alternative Recommendations"`)
- **Primary Purpose:** Multi-objective decarbonization decision support balancing carbon abatement against freight cost impacts and transit lead-time delays.
- **Main Functionality:** Calculates Pareto-optimal modal shifts and alternative sourcing corridors, renders an interactive **3D Scatter Trade-Off Space**, and manages the **Decarbonization Actions Register**.
- **Target User:** Procurement Directors, Logistics Network Engineers, and Sustainable Sourcing Leads.
- **Sustainability Support:** Translates carbon accounting into concrete, feasible operational decisions, demonstrating that shifting 50 candidate air shipments saves **1,566.5 t CO2e** and **INR 114.4M net** at a manageable transit lead-time trade-off (+12.1 days).

#### B. Screen Layout Explanation
1. **Three Core Operational Tabs:**
   - *Tab 1: ⚖️ Modal Shifts & TOPSIS Pareto:* Evaluates shifting candidate air shipments to road and rail.
   - *Tab 2: 🎯 Carbon Budget Simulator:* Live budget slider testing portfolio caps and penalty thresholds.
   - *Tab 3: 🌿 Sourcing & Nearshoring (CARBON.ALTERNATIVES):* Compares local vs international suppliers.
2. **Interactive 3D Trade-Off Scatter Space (Plotly WebGL):**
   - **X-Axis:** Carbon Reduction Potential (tonnes $\text{CO}_2\text{e}$).
   - **Y-Axis:** Cost Difference (INR).
   - **Z-Axis:** Lead-Time Delay (Days).
   - Marker color reflects the TOPSIS Pareto score; marker size reflects cargo payload.
3. **Trade-Off Weight Sliders:**
   - Sliders allowing the user to prioritize: $\text{CO}_2$ Weight, Cost Weight, and Delay Weight (sum normalized to 1.0).
4. **Recommended Candidate Corridors Table:**
   - Tabular ranking of specific shipments (e.g. `SHP0077 Mumbai ➔ London`) with exact savings metrics.

#### C. Step-by-Step User Instructions
1. Select **Alternative Recommendations** from the sidebar navigation.
2. Under **Tab 1 (Modal Shifts & TOPSIS)**, review the aggregate decarbonization potential card (**1,566.5 t CO2e potential savings**).
3. Interact with the **3D Trade-Off Scatter Space**: click and drag to rotate the 3D space, exploring the Pareto frontier of low-delay, high-abatement corridors.
4. Adjust the **Optimization Weights** sliders to match corporate priorities (e.g. increase $\text{CO}_2$ weight to 0.70).
5. Switch to **Tab 2 (Carbon Budget Simulator)** to simulate how a 20% carbon reduction mandate impacts total logistics freight expenditure.

#### D. Feature Explanations
| Feature | Operational Purpose | User Input Required | Backend Processing Engine | Resulting Visual Output |
| :--- | :--- | :--- | :--- | :--- |
| **3D Trade-Off Space** | Visualizes 3-dimensional multi-objective Pareto trade-offs | Orbit / Pan / Zoom in 3D | WebGL 3D scatter generation in Plotly | Interactive rotating 3D scatter plot |
| **TOPSIS Weight Engine** | Re-ranks freight shifts based on user priority | Weight sliders ($w_{\text{CO2}}, w_{\text{cost}}, w_{\text{delay}}$) | `src/recommendations.py:compute_modal_tradeoffs()` | Dynamically re-ordered recommendation table |
| **Budget Simulator** | Tests enterprise emissions caps against actual volume | Reduction target slider (10% - 50%) | Simulates modal shift combinations | Projected savings and financial ROI metrics |

#### E. Backend and Technical Explanation
- **Primary Source File:** [app/streamlit_app.py](file:///F:/capstone/Capstone/app/streamlit_app.py#L2062-L2300)
- **Recommendation Engine:** [src/recommendations.py](file:///F:/capstone/Capstone/src/recommendations.py)
- **Database Table:** Reads and updates `CARBON.ALTERNATIVES` and `CARBON.RECOMMENDATIONS_STATE`.
- **TOPSIS Mathematical Formulation:** Implemented in `src/recommendations.py:compute_modal_tradeoffs()` using normalized Euclidean distance to ideal solution vectors.

#### F. Error Handling and Troubleshooting
- **Zero Viable Alternatives:** If a shipment has no valid surface route (e.g. trans-oceanic without rail infrastructure), the system defaults to certified maritime corridors rather than rail.

---

### Screen 6: Chat History, Audit Trail & ESG Reporting

![Screen 6: Chat History and Reports](screenshots/screen_06.png)

#### A. Screen Overview
- **Screen Title:** Chat History, Audit Trail & ESG Reporting (`nav_choice == "Chat History & Reports"`)
- **Primary Purpose:** Regulatory compliance auditing, user inquiry logs, latency tracking, and automated executive ESG report generation.
- **Main Functionality:** Displays an immutable audit trail of all AI assistant interactions, provides feedback analytics, and exports standardized compliance summaries adhering to the **GLEC Framework** and **EU CSRD**.
- **Target User:** Compliance Auditors, Enterprise Quality Managers, and ESG Reporting Leads.
- **Sustainability Support:** Guarantees transparency and audit readiness, ensuring third-party certifiers can inspect every calculation, tool invocation, and user feedback rating.

#### B. Screen Layout Explanation
1. **Three Core Activity KPI Cards:**
   - *Total Logged Inquiries:* Cumulative audit volume (`2,666+ logs`).
   - *Positive Ratings (👍):* Number of verified helpful responses.
   - *Average Response Latency:* Real-time response speed (`121.5 ms`).
2. **Search and Date Filtering Toolbar:**
   - Filter logs by keyword, session ID, tool used, or date range.
3. **Comprehensive Audit Table:**
   - Columns: `Timestamp`, `Session ID`, `User Query`, `Tool Invoked`, `Latency (ms)`, `Data Classification`, `Feedback Rating`.
4. **Executive ESG Report Generator:**
   - Buttons to generate and download official PDF / CSV summary packages.

#### C. Step-by-Step User Instructions
1. Select **Chat History & Reports** from the sidebar navigation.
2. Review overall latency and user satisfaction metrics in the top cards.
3. Use the **Search Queries** text box to locate specific past conversations or tool calls.
4. Expand any audit log row to inspect the full prompt, tool parameters, and response text.
5. Click **Generate ESG Executive Summary** to create a printable audit-ready document.

#### D. Feature Explanations
| Feature | Operational Purpose | User Input Required | Backend Processing Engine | Resulting Visual Output |
| :--- | :--- | :--- | :--- | :--- |
| **Audit Trail Table** | Provides regulatory traceability of all automated AI decisions | Search keywords | SQL query on `CARBON.CHAT_LOGS` | Interactive sortable data table |
| **Latency Benchmark Monitor** | Tracks response latency to prevent system bottlenecks | None (Automatic) | Computes mean and max `RESPONSE_MS` | Metric card with millisecond precision |
| **Executive ESG Generator** | Produces compliance reports for stakeholders | Button click | `src/esg_report_generator.py` compiles KPIs | Downloadable report file |

#### E. Backend and Technical Explanation
- **Primary Source File:** [app/streamlit_app.py](file:///F:/capstone/Capstone/app/streamlit_app.py#L2407-L2512)
- **Database Helpers:** `src/query_functions.py:get_chat_logs()`, `update_chat_feedback()`
- **SQL Source:** `SELECT * FROM CARBON.CHAT_LOGS ORDER BY CREATED_AT DESC`

#### F. Error Handling and Troubleshooting
- **No Log Records Found:** If the database was recently initialized, the screen displays a confirmation message that the audit logger is running in listening mode.

---

### Screen 7: Keylight Enterprise Biometric & Passkey Access

![Screen 7: Keylight Access](screenshots/screen_07.png)

#### A. Screen Overview
- **Screen Title:** Keylight Enterprise Biometric & Passkey Access (`nav_choice == "Sign In / Keylight Access"`)
- **Primary Purpose:** Enterprise authentication gate, user identity verification, and Role-Based Access Control (RBAC) initialization.
- **Main Functionality:** Secures the platform via WebAuthn/FIDO2 passkey simulation, standard credentials, and SSO OAuth providers (Google, Apple, GitHub), ensuring only authorized personnel access Scope 3 carbon records.
- **Target User:** All enterprise users (Logistics Planners, ESG Directors, Procurement Leads, and System Administrators).
- **Sustainability Support:** Protects sensitive corporate logistics data, commercial shipping tariffs, and supplier sustainability ratings from unauthorized access.

#### B. Screen Layout Explanation
1. **Left Brand Column:**
   - High-fidelity Keylight brand card with dark aesthetic, ambient lighting, customer testimonial quote, and trusted enterprise badges.
2. **Right Authentication Form Column:**
   - *Passkey Quick-Unlock Button:* Instant biometric one-click login (`🔑 Unlock using a passkey • [Most secure]`).
   - *Credential Form:* Username/Email input, password field, "Remember me" checkbox, and "Forgot key?" link.
   - *SSO Provider Buttons:* Single-click OAuth buttons for Google (`🌐`), Apple (`🍎`), and GitHub (`🐙`).
   - *Footer Links:* Terms of service, privacy policy, and support channels.

#### C. Step-by-Step User Instructions
1. Navigate to the base URL: `http://localhost:8501`. If unauthenticated, Screen 7 renders automatically.
2. **Method 1 (Recommended):** Click **🔑 Unlock using a passkey** for immediate biometric sign-in.
3. **Method 2:** Enter your corporate email (`harsh@carbonwise.ai`) and password, then click **Sign in**.
4. **Method 3:** Click **🌐 Google** or **🐙 GitHub** for SSO federated authentication.
5. Upon successful verification, a green confirmation toast displays and redirects you to the **Home Dashboard**.

#### D. Feature Explanations
| Feature | Operational Purpose | User Input Required | Backend Processing Engine | Resulting Visual Output |
| :--- | :--- | :--- | :--- | :--- |
| **Passkey Unlock** | Provides passwordless biometric authentication | Button click | Simulates WebAuthn handshake and validates session | Redirects to Home Dashboard |
| **Credential Sign-In** | Standard password-based enterprise authentication | Email & Password | Validates credentials against app user store | Session token stored in `st.session_state` |
| **SSO OAuth Gateway** | Third-party enterprise identity federation | Provider button click | Simulates OAuth 2.0 PKCE exchange | Authenticated session with provider badge |

#### E. Backend and Technical Explanation
- **Primary Source File:** [app/streamlit_app.py](file:///F:/capstone/Capstone/app/streamlit_app.py#L550-L730)
- **Session State Variables:** `st.session_state.authenticated = True`, `st.session_state.auth_user = "harsh@carbonwise.ai"`
- **Execution Barrier:** Employs `st.stop()` to halt rendering of all internal dashboards until identity verification succeeds.

#### F. Error Handling and Troubleshooting
- **Blank Credentials:** If the user submits an empty email field, an error banner appears: *"Please enter a valid email or username."*
- **Sign Out:** Users can revoke active sessions at any time using the sidebar **🚪 Sign Out** button.

---

## 6. MLOps, Continuous Drift Governance & Model Lineage

To prevent model degradation across seasonal logistics shifts, CarbonIQ incorporates an automated MLOps monitoring and retraining loop:

```mermaid
flowchart LR
    NewData[Incoming Monthly Shipments] --> DriftEngine["Statistical Drift Engine\n(mlops/drift_check.py)"]
    DriftEngine --> KSTest{"Kolmogorov-Smirnov\np-value < 0.05?"}
    DriftEngine --> PSITest{"Population Stability Index\nPSI > 0.25?"}

    KSTest -- No Drift --> Continue[Maintain Champion v2.0]
    PSITest -- No Drift --> Continue

    KSTest -- Drift Detected --> RetrainTrigger[Trigger Automated Retraining Pipeline]
    PSITest -- Drift Detected --> RetrainTrigger

    RetrainTrigger --> TrainSplit["Chronological Split & Model Tournament\n(mlops/retrain_pipeline.py)"]
    TrainSplit --> ValidateChampion{"Candidate MAE <\nCurrent Champion MAE?"}
    ValidateChampion -- Yes --> Promote["Promote to Champion\nUpdate mlops/model_registry.json"]
    ValidateChampion -- No --> LogWarning["Log Warning to MLOps Registry\nRetain Current Model"]
```

- **Drift Test Implementation:** Implemented in [mlops/drift_check.py](file:///F:/capstone/Capstone/mlops/drift_check.py) using `scipy.stats.ks_2samp`.
- **Model Registry Storage:** Maintained in [mlops/model_registry.json](file:///F:/capstone/Capstone/mlops/model_registry.json), recording timestamp, model version, hyperparameter values, and validation error bounds.
- **CI/CD Integration:** Automated daily and push-triggered retraining workflow configured in [.github/workflows/retrain.yml](file:///F:/capstone/Capstone/.github/workflows/retrain.yml).

---

## 7. Enterprise Security, Role-Based Access Control (RBAC) & Data Privacy

CarbonIQ enforces strict Role-Based Access Control (**RBAC**) configured via the active persona selector in the sidebar:

| Operating Persona | Permitted Dashboard Screens | Capabilities & Access Rights | Restricted Features |
| :--- | :--- | :--- | :--- |
| **Logistics Planner** | Screens 1, 2, 4, 5 | View shipments, execute AI chat, explore modal alternatives | Cannot modify carbon reduction goals or retrain models |
| **ESG Director** | Screens 1, 3, 4, 5, 6 | Full executive access, export ESG reports, adjust budget caps | Read-only access to raw database tables |
| **Supply Auditor** | Screens 2, 6, 7 | Full audit access, inspect raw logs, verify GLEC arithmetic | Cannot execute hypothetical simulation overrides |
| **System Administrator** | All Screens (1 to 7) | Trigger model retraining, configure HANA credentials, manage users | None (Superuser access) |

---

## 8. Comprehensive Troubleshooting Guide

| Issue / Error Symptom | Root Cause | Immediate Remediation Step |
| :--- | :--- | :--- |
| **`SAP HANA Cloud connection unavailable`** | HANA Cloud instance paused or invalid `.env` host | No action required. Platform transparently engages the local SQLite engine (`carbon_local.db`). To reconnect HANA, verify instance state in SAP BTP Cockpit. |
| **`TypeError: list indices must be integers or slices`** | Outdated module cache in running process | Cleared in v2.4.0. Both list and dictionary returns are defensively handled in `src/supplier_intelligence.py` and `app/streamlit_app.py`. |
| **`KeyError: 'total_potential_savings_tonnes'`** | Mismatched metric naming keys in recommendations | Cleared in v2.4.0. `get_recommendations_summary_metrics()` provides dual-schema keys (`total_potential_savings_tonnes` and `total_impact_tonnes`). |
| **Blank Screen on First Browser Load** | First-time Streamlit onboarding email prompt | Configured in `~/.streamlit/config.toml` with `gatherUsageStats = false` to suppress prompt. |
| **Port 8501 Already in Use** | Lingering background Python process | Run PowerShell command: `$p = Get-NetTCPConnection -LocalPort 8501; Stop-Process -Id $p.OwningProcess -Force` then restart. |
| **Low Contrast / Unreadable Chart** | System browser in forced high-contrast mode | Toggle the Streamlit theme from the top-right menu to **Dark Mode** to align with the glassmorphism 3D palette. |

---

## 9. Technical Glossary of Terms

- **Scope 3 Category 4:** Upstream transportation and distribution emissions resulting from freight purchased by the reporting company.
- **GLEC Framework:** Global Logistics Emissions Council standard providing globally recognized calculation methodologies and default emissions factors.
- **Emission Factor ($EF$):** Standard multiplier expressed in $\text{kg CO}_2\text{e} / \text{tonne-km}$ measuring greenhouse gas intensity per unit of transport work.
- **sMAPE (Symmetric Mean Absolute Percentage Error):** An accuracy metric with bounded range ($0\%$ to $200\%$) that treats over-forecasts and under-forecasts equally.
- **TOPSIS:** Technique for Order of Preference by Similarity to Ideal Solution; a multi-criteria decision method ranking alternatives based on Euclidean distance to an ideal solution.
- **Data Provenance:** Documented audit trail recording whether an analytical figure originates from verified sensors, statistical ML models, or hypothetical simulations.
- **Population Stability Index (PSI):** Statistical metric quantifying how significantly an operational data distribution has shifted away from the reference training baseline.

---

## 10. Source Code Index & System Component Directory

```
F:\capstone\Capstone\
│
├── app/
│   └── streamlit_app.py                # Main 3D glassmorphism decision cockpit (Screens 1 to 7)
│
├── agent/
│   ├── agent.py                        # CarbonAgent orchestrator and tool execution engine
│   ├── context_manager.py              # Multi-turn conversation state memory and entity tracker
│   ├── intent_recognizer.py            # Multi-intent semantic router with fallback heuristics
│   ├── root_cause_analyzer.py          # Root-cause decomposition engine for "Why?" queries
│   ├── response_generator.py           # Structured Markdown synthesizer with provenance tags
│   └── agent_tools.py                  # 8 Core deterministic analytical tools
│
├── ml/
│   ├── forecaster.py                   # 6-Model time-series tournament and champion ensemble
│   ├── estimator.py                    # Spatial Random Forest missing payload/distance imputer
│   ├── anomaly_detector.py             # Z-score statistical shipment anomaly flagger
│   └── what_if_simulator.py            # Scenario simulator for hypothetical corridor shifts
│
├── mlops/
│   ├── drift_check.py                  # Kolmogorov-Smirnov and PSI distribution drift monitor
│   ├── data_quality.py                 # Automated data completeness and validation checker
│   ├── retrain_pipeline.py             # Model retraining loop and champion promotion gate
│   └── model_registry.json             # Serialized model versions, hyperparameters, and metrics
│
├── src/
│   ├── db.py                           # Resilient dual-mode DatabaseManager (HANA Cloud + SQLite)
│   ├── query_functions.py              # Analytical database query abstraction layer
│   ├── recommendations.py              # TOPSIS multi-objective trade-off optimizer
│   ├── supplier_intelligence.py        # Supplier sustainability scorecards and comparative logic
│   ├── recommendations_manager.py      # Decarbonization initiatives state and abatement metrics
│   ├── goal_tracker.py                 # Enterprise carbon budget caps and glidepath monitor
│   └── esg_report_generator.py         # Automated compliance report generation utility
│
├── evaluation/
│   ├── evaluate_forecaster.py          # Time-series benchmark vs Naive baseline (37.1% gain)
│   ├── evaluate_agent.py               # 50-Question agent benchmark (100% routing accuracy)
│   └── test_benchmarks.py              # Pytest/unittest CI/CD benchmark integration
│
├── tests/
│   └── test_conversational_agent.py    # Unit tests for greetings, context tracking, and guardrails
│
└── docs/
    └── user-guide/
        ├── CarbonIQ_User_Guide.md      # This complete user guide & system reference manual
        ├── CarbonIQ_User_Guide.pdf     # High-fidelity publication PDF document
        ├── screenshots/                # Actual high-resolution application screenshots (Screens 1-7)
        └── diagrams/                   # 6 Standalone Mermaid workflow and architecture diagrams
```

---
*© 2026 CarbonIQ Development Team. All rights reserved. Conforms to GLEC Framework v2.0 and GHG Protocol Corporate Standards.*
