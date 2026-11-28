"""
Generates high-resolution technical architecture diagrams and evaluation charts
for the CarbonWise Comprehensive Technical Report PDF.
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

os.makedirs("docs/figures", exist_ok=True)

# Set global styles
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#cbd5e1'
plt.rcParams['axes.linewidth'] = 0.8

# ==============================================================================
# FIGURE 1: End-to-End System Architecture Blueprint
# ==============================================================================
def create_system_architecture():
    fig, ax = plt.subplots(figsize=(12, 7.5), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    # Background
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#ffffff')

    # Title Banner
    ax.text(50, 97, "CARBONWISE END-TO-END SYSTEM ARCHITECTURE", 
            ha='center', va='center', fontsize=15, fontweight='bold', color='#0f172a')
    ax.text(50, 94, "Multi-Tier Cloud-Native Architecture with Agentic Decision Support & MLOps Lifecycle", 
            ha='center', va='center', fontsize=9.5, color='#475569')

    # Layer 1: Presentation Layer
    p1 = patches.FancyBboxPatch((4, 76), 92, 15, boxstyle="round,pad=0.5,rounding_size=1.5",
                                ec="#0284c7", fc="#f0f9ff", lw=1.5)
    ax.add_patch(p1)
    ax.text(7, 88.5, "PRESENTATION & EXPERIENCE LAYER (Streamlit 3D / Web Client)", 
            fontsize=10.5, fontweight='bold', color="#0369a1")
    
    # Presentation cards
    screens = [
        ("Executive 3D Dashboard", "KPIs & Emissions Hotspots"),
        ("Shipment Mgmt & Ingestion", "Haversine Auto-Imputation"),
        ("AI Anomaly & Alert Center", "Isolation Forest & Z-Scores"),
        ("What-If Scenario Simulator", "Single & Multi-Leg Shifts"),
        ("Forecaster & Predictions", "Champion Ensemble & Bounds"),
        ("AI Grounded Assistant", "Evidence Panel & Provenance"),
        ("Trade-Offs & Alternatives", "TOPSIS Pareto Optimization"),
        ("ESG Disclosure & MLOps", "Scope 3 & Drift Health")
    ]
    for idx, (title, sub) in enumerate(screens):
        x = 6 + (idx % 4) * 22.5
        y = 82 if idx < 4 else 77.2
        card = patches.FancyBboxPatch((x, y), 21.2, 4.3, boxstyle="round,pad=0.3,rounding_size=0.8",
                                     ec="#bae6fd", fc="#ffffff", lw=1)
        ax.add_patch(card)
        ax.text(x + 10.6, y + 2.6, title, ha='center', va='center', fontsize=7.2, fontweight='bold', color='#0f172a')
        ax.text(x + 10.6, y + 1.1, sub, ha='center', va='center', fontsize=5.8, color='#64748b')

    # Arrow Down
    ax.annotate('', xy=(50, 72.5), xytext=(50, 76),
                arrowprops=dict(facecolor='#0284c7', edgecolor='#0284c7', width=2, headwidth=7))

    # Layer 2: Intelligence & Agentic Layer
    p2 = patches.FancyBboxPatch((4, 53), 92, 19.5, boxstyle="round,pad=0.5,rounding_size=1.5",
                                ec="#059669", fc="#ecfdf5", lw=1.5)
    ax.add_patch(p2)
    ax.text(7, 69.5, "INTELLIGENCE & AGENTIC ORCHESTRATION LAYER", 
            fontsize=10.5, fontweight='bold', color="#047857")

    # Agent sub-components
    agent_boxes = [
        ("Context Manager", "Multi-turn session memory\nConversation state tracking", 6, 55, 19),
        ("Intent Recognizer", "Hybrid Semantic Classifier\nArgument extraction engine", 26.5, 55, 19),
        ("Grounded Tool Executor", "15 Domain Tools: SQL, ML,\nForecasting & TOPSIS engine", 47, 55, 23.5),
        ("Response Generator", "Provenance-aware synthesis\nData audit & citation tags", 72, 55, 22.5),
    ]
    for title, desc, x, y, w in agent_boxes:
        card = patches.FancyBboxPatch((x, y), w, 11.5, boxstyle="round,pad=0.4,rounding_size=0.8",
                                     ec="#a7f3d0", fc="#ffffff", lw=1)
        ax.add_patch(card)
        ax.text(x + w/2, y + 9.2, title, ha='center', va='center', fontsize=8, fontweight='bold', color='#065f46')
        ax.text(x + w/2, y + 4.8, desc, ha='center', va='center', fontsize=6.8, color='#334155', multialignment='center')

    # Arrow Down
    ax.annotate('', xy=(50, 49.5), xytext=(50, 53),
                arrowprops=dict(facecolor='#059669', edgecolor='#059669', width=2, headwidth=7))

    # Layer 3: Analytics & ML Engine
    p3 = patches.FancyBboxPatch((4, 30), 92, 19.5, boxstyle="round,pad=0.5,rounding_size=1.5",
                                ec="#7c3aed", fc="#f5f3ff", lw=1.5)
    ax.add_patch(p3)
    ax.text(7, 46.5, "MACHINE LEARNING, FORECASTING & OPTIMIZATION ENGINES", 
            fontsize=10.5, fontweight='bold', color="#6d28d9")

    ml_boxes = [
        ("Gap-Filling Estimator", "Random Forest Regressor\nHaversine Geocoding\nSupplier Load Profile", 6, 32, 21),
        ("Champion Forecaster", "Ensemble Blend (RF + MA)\nRidge L2 + Fourier Harmonics\n90% Confidence Corridor", 28.5, 32, 22),
        ("Anomaly Detection", "Multivariate Isolation Forest\nCorridor Z-Scores (>3σ)\nRoot Cause Attribution", 52, 32, 21),
        ("TOPSIS Trade-Offs", "Pareto Frontier Optimization\nCO2 vs Cost vs Lead Time\nKnapsack Budget Selection", 74.5, 32, 20),
    ]
    for title, desc, x, y, w in ml_boxes:
        card = patches.FancyBboxPatch((x, y), w, 11.5, boxstyle="round,pad=0.4,rounding_size=0.8",
                                     ec="#ddd6fe", fc="#ffffff", lw=1)
        ax.add_patch(card)
        ax.text(x + w/2, y + 9.2, title, ha='center', va='center', fontsize=8, fontweight='bold', color='#5b21b6')
        ax.text(x + w/2, y + 4.8, desc, ha='center', va='center', fontsize=6.8, color='#334155', multialignment='center')

    # Arrow Down
    ax.annotate('', xy=(35, 26.5), xytext=(35, 30),
                arrowprops=dict(facecolor='#7c3aed', edgecolor='#7c3aed', width=2, headwidth=7))
    ax.annotate('', xy=(75, 26.5), xytext=(75, 30),
                arrowprops=dict(facecolor='#d97706', edgecolor='#d97706', width=2, headwidth=7))

    # Layer 4: Data Layer & MLOps
    p4 = patches.FancyBboxPatch((4, 4), 58, 22.5, boxstyle="round,pad=0.5,rounding_size=1.5",
                                ec="#0f766e", fc="#f0fdfa", lw=1.5)
    ax.add_patch(p4)
    ax.text(7, 23.5, "PERSISTENCE & DATABASE ABSTRACTION (CARBON Schema)", 
            fontsize=10, fontweight='bold', color="#0f766e")
    
    db_items = [
        "CARBON.SUPPLIERS", "CARBON.EMISSION_FACTORS", "CARBON.SHIPMENTS",
        "CARBON.SHIPMENTS_TRUTH", "CARBON.EMISSION_RESULTS", "CARBON.FORECASTS",
        "CARBON.ALTERNATIVES", "CARBON.CHAT_LOGS"
    ]
    for idx, table in enumerate(db_items):
        col = idx % 2
        row = idx // 2
        tx = 7 + col * 28
        ty = 18 - row * 4.2
        tcard = patches.FancyBboxPatch((tx, ty), 26, 3.4, boxstyle="round,pad=0.2,rounding_size=0.6",
                                      ec="#99f6e4", fc="#ffffff", lw=0.8)
        ax.add_patch(tcard)
        ax.text(tx + 13, ty + 1.7, table, ha='center', va='center', fontsize=7, fontweight='bold', color='#115e59')

    # Layer 5: MLOps Monitoring
    p5 = patches.FancyBboxPatch((64, 4), 32, 22.5, boxstyle="round,pad=0.5,rounding_size=1.5",
                                ec="#d97706", fc="#fffbeb", lw=1.5)
    ax.add_patch(p5)
    ax.text(66, 23.5, "MLOPS & CONTINUOUS RELIABILITY", 
            fontsize=9.5, fontweight='bold', color="#b45309")
    
    mlops_items = [
        ("Data Quality Gate", "Pass rate >= 95% threshold"),
        ("Feature Drift (KS-Test)", "Two-sample continuous test"),
        ("Categorical Drift (Chi-Sq)", "Transport mode distribution"),
        ("Model Registry & CI/CD", "Automated retraining loop")
    ]
    for idx, (mtitle, mdesc) in enumerate(mlops_items):
        my = 18.2 - idx * 4.3
        mcard = patches.FancyBboxPatch((66, my), 28, 3.5, boxstyle="round,pad=0.2,rounding_size=0.6",
                                       ec="#fde68a", fc="#ffffff", lw=0.8)
        ax.add_patch(mcard)
        ax.text(68, my + 2.2, mtitle, fontsize=7.2, fontweight='bold', color='#92400e')
        ax.text(68, my + 0.9, mdesc, fontsize=6.0, color='#78350f')

    plt.tight_layout()
    plt.savefig("docs/figures/fig1_system_architecture.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Created fig1_system_architecture.png")


# ==============================================================================
# FIGURE 2: Agentic AI Workflow & Grounded Evidence Architecture
# ==============================================================================
def create_agent_workflow():
    fig, ax = plt.subplots(figsize=(12, 6.8), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#ffffff')

    ax.text(50, 96, "GROUNDED AGENTIC DECISION-SUPPORT WORKFLOW", 
            ha='center', va='center', fontsize=14, fontweight='bold', color='#0f172a')
    ax.text(50, 92.5, "Zero-Hallucination Semantic Routing, Tool Grounding, and Data Provenance Pipeline", 
            ha='center', va='center', fontsize=9, color='#475569')

    boxes = [
        ("1. User Request", "Natural language query\nor scenario prompt", 4, 66, 16, "#f1f5f9", "#475569"),
        ("2. Context Manager", "Session history retrieval\nActive persona & entity state", 24, 66, 17, "#f0f9ff", "#0284c7"),
        ("3. Intent Recognizer", "Semantic keyword + regex\nRule & embedding classifier", 45, 66, 18, "#ecfdf5", "#059669"),
        ("4. Argument Parser", "Extract entities: suppliers,\nroutes, dates, modes", 67, 66, 17, "#f5f3ff", "#7c3aed"),
        ("5. Tool Dispatcher", "Routes to 1 of 15 tools\nSafety & sandbox validation", 87, 66, 12, "#fffbeb", "#d97706"),
    ]

    for title, desc, x, y, w, bg, border in boxes:
        card = patches.FancyBboxPatch((x, y), w, 18, boxstyle="round,pad=0.4,rounding_size=1",
                                     ec=border, fc=bg, lw=1.2)
        ax.add_patch(card)
        ax.text(x + w/2, y + 13.5, title, ha='center', va='center', fontsize=8.5, fontweight='bold', color=border)
        ax.text(x + w/2, y + 6.5, desc, ha='center', va='center', fontsize=7.2, color='#334155', multialignment='center')

    # Horizontal arrows
    for i in range(4):
        x1 = boxes[i][2] + boxes[i][4]
        x2 = boxes[i+1][2]
        ax.annotate('', xy=(x2, 75), xytext=(x1, 75),
                    arrowprops=dict(facecolor='#64748b', edgecolor='#64748b', width=1.5, headwidth=6))

    # Downward tool execution block
    ax.annotate('', xy=(50, 48), xytext=(50, 58),
                arrowprops=dict(facecolor='#059669', edgecolor='#059669', width=2, headwidth=7))
    ax.text(53, 53, "Tool Invocation", fontsize=7.5, fontweight='bold', color='#059669')

    # Tool Execution Grid
    tool_grid = patches.FancyBboxPatch((10, 24), 80, 24, boxstyle="round,pad=0.5,rounding_size=1.2",
                                      ec="#059669", fc="#f0fdf4", lw=1.5)
    ax.add_patch(tool_grid)
    ax.text(13, 44.5, "GROUNDED TOOL EXECUTION REPERTOIRE (15 Specialized Enterprise Tools)", 
            fontsize=9.5, fontweight='bold', color="#166534")

    tools = [
        "query_shipments (SQL Read)", "calculate_emissions (Factor)", "predict_missing (RF Gap Fill)",
        "forecast_emissions (Ensemble)", "find_alternatives (Modal Shift)", "generate_report (Scope 3 CSV)",
        "detect_anomalies (IsoForest)", "simulate_what_if (Scenario Engine)", "get_supplier_scorecards (Tiering)",
        "simulate_budget (Knapsack)", "analyze_root_cause (Attribution)", "dynamic_sql_query (Ad-Hoc Data)"
    ]
    for idx, tname in enumerate(tools):
        r = idx // 4
        c = idx % 4
        tx = 12 + c * 19.5
        ty = 37.5 - r * 6.2
        tbox = patches.FancyBboxPatch((tx, ty), 18.5, 4.8, boxstyle="round,pad=0.2,rounding_size=0.6",
                                     ec="#86efac", fc="#ffffff", lw=0.8)
        ax.add_patch(tbox)
        ax.text(tx + 9.25, ty + 2.4, tname, ha='center', va='center', fontsize=6.8, fontweight='bold', color='#14532d')

    # Down to synthesis
    ax.annotate('', xy=(50, 16), xytext=(50, 24),
                arrowprops=dict(facecolor='#0284c7', edgecolor='#0284c7', width=2, headwidth=7))

    # Synthesis block
    syn = patches.FancyBboxPatch((10, 3), 80, 13, boxstyle="round,pad=0.4,rounding_size=1",
                                ec="#0284c7", fc="#f0f9ff", lw=1.2)
    ax.add_patch(syn)
    ax.text(13, 13, "PROVENANCE SYNTHESIS & AUDITABLE LOGGING", fontsize=9, fontweight='bold', color='#0369a1')
    ax.text(50, 7.5, "Enforces Strict Separation: Measured [Database] vs Calculated [Activity x Factor] vs Estimated [ML Gap Fill]\n"
                     "Populates Collapsible Grounded Evidence Panel & Logs Query, Tool Args, Latency, and Feedback to CARBON.CHAT_LOGS",
            ha='center', va='center', fontsize=7.2, color='#1e293b')

    plt.tight_layout()
    plt.savefig("docs/figures/fig2_agent_workflow.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Created fig2_agent_workflow.png")


# ==============================================================================
# FIGURE 3: Forecaster Pipeline & Multi-Model Competition
# ==============================================================================
def create_forecaster_pipeline():
    fig, ax = plt.subplots(figsize=(12, 6.8), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#ffffff')

    ax.text(50, 96, "TIME-SERIES EMISSIONS FORECASTER PIPELINE", 
            ha='center', va='center', fontsize=14, fontweight='bold', color='#0f172a')
    ax.text(50, 92.5, "Multi-Model Competition, Chronological Splitting, and Confidence Corridor Derivation", 
            ha='center', va='center', fontsize=9, color='#475569')

    steps = [
        ("1. Data Aggregation", "Weekly rollup (W-MON)\n52-53 time periods\nShipment emissions", 4, 68, 17),
        ("2. Feature Pipeline", "Lags (t-1, t-2, t-3)\nFourier Seasonality\nSurge indicators", 24.5, 68, 17),
        ("3. Split Protocol", "Strict Chronological\n75% Train (Historical)\n25% Out-of-sample Test", 45, 68, 17),
        ("4. Competition Suite", "6 Models evaluated\nMAE, RMSE, sMAPE\nCross-validation", 65.5, 68, 17),
        ("5. Prediction Bounds", "90% Confidence Interval\nResidual std-dev error\nHierarchical forecast", 86, 68, 13),
    ]

    for title, desc, x, y, w in steps:
        card = patches.FancyBboxPatch((x, y), w, 18, boxstyle="round,pad=0.4,rounding_size=1",
                                     ec="#7c3aed", fc="#f5f3ff", lw=1.2)
        ax.add_patch(card)
        ax.text(x + w/2, y + 13.5, title, ha='center', va='center', fontsize=8.2, fontweight='bold', color='#6d28d9')
        ax.text(x + w/2, y + 6.5, desc, ha='center', va='center', fontsize=7.0, color='#334155', multialignment='center')

    for i in range(4):
        x1 = steps[i][2] + steps[i][4]
        x2 = steps[i+1][2]
        ax.annotate('', xy=(x2, 77), xytext=(x1, 77),
                    arrowprops=dict(facecolor='#7c3aed', edgecolor='#7c3aed', width=1.5, headwidth=6))

    # Bottom Area: Model Leaderboard
    p_comp = patches.FancyBboxPatch((4, 6), 92, 55, boxstyle="round,pad=0.5,rounding_size=1.2",
                                   ec="#cbd5e1", fc="#f8fafc", lw=1)
    ax.add_patch(p_comp)
    ax.text(7, 57, "EMPIRICAL MODEL COMPETITION LEADERBOARD (Out-of-Sample Test Window)", 
            fontsize=10.5, fontweight='bold', color="#0f172a")

    models = [
        ("Naive Persistence (Next = Last)", "37,083.6 kg", "46,509.4 kg", "69.3%", "Baseline", "#94a3b8"),
        ("3-Period Rolling Moving Average", "29,497.4 kg", "33,943.4 kg", "61.2%", "+20.5% Gain", "#3b82f6"),
        ("Holt Linear Exponential Smoothing", "30,302.0 kg", "37,540.1 kg", "56.8%", "+18.3% Gain", "#06b6d4"),
        ("Regularized Ridge Regressor (L2)", "36,906.7 kg", "42,204.2 kg", "76.8%", "+0.5% Gain", "#8b5cf6"),
        ("Random Forest Regressor (Trees)", "31,975.3 kg", "40,285.3 kg", "69.7%", "+13.8% Gain", "#f59e0b"),
        ("Champion Ensemble Blend (RF + MA)", "23,315.1 kg", "30,659.6 kg", "51.4%", "CHAMPION (+37.1%)", "#10b981")
    ]

    # Table Header
    headers = ["Model Candidate Architecture", "Test MAE", "Test RMSE", "sMAPE (%)", "Outcome & Gain"]
    h_x = [7, 45, 60, 74, 86]
    for idx, h in enumerate(headers):
        ax.text(h_x[idx], 52, h, fontsize=8.2, fontweight='bold', color='#475569')

    ax.plot([6, 94], [50, 50], color='#cbd5e1', lw=1)

    for idx, (mname, mae, rmse, smape, status, col) in enumerate(models):
        y = 44 - idx * 6.5
        row_bg = "#ecfdf5" if "CHAMPION" in status else ("#ffffff" if idx % 2 == 0 else "#f1f5f9")
        rcard = patches.FancyBboxPatch((6, y - 1.5), 88, 5.2, boxstyle="round,pad=0.2,rounding_size=0.5",
                                      ec=col if "CHAMPION" in status else "#e2e8f0", fc=row_bg, lw=1.2 if "CHAMPION" in status else 0.6)
        ax.add_patch(rcard)
        ax.text(h_x[0], y + 1, mname, fontsize=8.0, fontweight='bold' if "CHAMPION" in status else 'normal', color='#0f172a')
        ax.text(h_x[1], y + 1, mae, fontsize=8.0, color='#334155')
        ax.text(h_x[2], y + 1, rmse, fontsize=8.0, color='#334155')
        ax.text(h_x[3], y + 1, smape, fontsize=8.0, color='#334155')
        ax.text(h_x[4], y + 1, status, fontsize=8.0, fontweight='bold', color=col)

    plt.tight_layout()
    plt.savefig("docs/figures/fig3_forecaster_pipeline.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Created fig3_forecaster_pipeline.png")


# ==============================================================================
# FIGURE 4: TOPSIS Pareto Multi-Criteria Decision Space
# ==============================================================================
def create_topsis_optimization():
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#ffffff')

    ax.text(50, 96, "MULTI-OBJECTIVE TOPSIS PARETO TRADE-OFF ENGINE", 
            ha='center', va='center', fontsize=14, fontweight='bold', color='#0f172a')
    ax.text(50, 92.5, "Balancing CO2 Emission Abatement, Financial Cost Impacts, and Supply Chain Lead Times", 
            ha='center', va='center', fontsize=9, color='#475569')

    # Steps boxes
    t_steps = [
        ("1. Candidate Space", "High-emission Air & Road\nmodal shift options\nNearshoring suppliers", 4, 62, 21),
        ("2. Vector Normalization", "Normalize matrix C_ij\nEqualize scales between\nkg, INR, and days", 28, 62, 21),
        ("3. Priority Weighting", "Assign weights w_j\nBalanced [40:30:30]\nCarbon-First [70:15:15]", 52, 62, 21),
        ("4. Relative Closeness", "Ideal best (A+) & worst (A-)\nEuclidean distances S+, S-\nScore C_i in [0, 1]", 76, 62, 20),
    ]

    for title, desc, x, y, w in t_steps:
        card = patches.FancyBboxPatch((x, y), w, 22, boxstyle="round,pad=0.4,rounding_size=1",
                                     ec="#d97706", fc="#fffbeb", lw=1.2)
        ax.add_patch(card)
        ax.text(x + w/2, y + 16.5, title, ha='center', va='center', fontsize=8.5, fontweight='bold', color='#b45309')
        ax.text(x + w/2, y + 8, desc, ha='center', va='center', fontsize=7.2, color='#334155', multialignment='center')

    for i in range(3):
        x1 = t_steps[i][2] + t_steps[i][4]
        x2 = t_steps[i+1][2]
        ax.annotate('', xy=(x2, 73), xytext=(x1, 73),
                    arrowprops=dict(facecolor='#d97706', edgecolor='#d97706', width=1.5, headwidth=6))

    # Bottom Area: The 4 Strategic Profiles
    p_profiles = patches.FancyBboxPatch((4, 6), 92, 48, boxstyle="round,pad=0.5,rounding_size=1.2",
                                       ec="#cbd5e1", fc="#f8fafc", lw=1)
    ax.add_patch(p_profiles)
    ax.text(7, 50, "STRATEGIC PRIORITY PROFILES & MATHEMATICAL WEIGHTS", 
            fontsize=10.5, fontweight='bold', color="#0f172a")

    profiles = [
        ("Balanced Strategy", "w = [0.40, 0.30, 0.30]", "Harmonizes carbon abatement, budget neutrality, and customer SLAs without extreme tradeoffs.", "#3b82f6"),
        ("Carbon-First Strategy", "w = [0.70, 0.15, 0.15]", "Prioritizes aggressive GHG reduction to achieve Science-Based Targets (SBTi) regardless of minor delays.", "#10b981"),
        ("Cost-First Strategy", "w = [0.20, 0.60, 0.20]", "Selects modal shifts that maximize bottom-line freight savings while securing modest carbon reductions.", "#f59e0b"),
        ("Speed-First Strategy", "w = [0.20, 0.20, 0.60]", "Restricts interventions strictly to shifts with minimal delivery delay penalty (< 3-5 days).", "#8b5cf6"),
    ]

    for idx, (pname, weights, pdesc, pcol) in enumerate(profiles):
        y = 39 - idx * 10
        card = patches.FancyBboxPatch((6, y), 88, 8, boxstyle="round,pad=0.3,rounding_size=0.6",
                                     ec=pcol, fc="#ffffff", lw=1)
        ax.add_patch(card)
        ax.text(8.5, y + 4.8, pname, fontsize=8.5, fontweight='bold', color=pcol)
        ax.text(32, y + 4.8, weights, fontsize=8.0, fontweight='bold', color='#475569')
        ax.text(8.5, y + 1.8, pdesc, fontsize=7.2, color='#334155')

    plt.tight_layout()
    plt.savefig("docs/figures/fig4_topsis_optimization.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Created fig4_topsis_optimization.png")


# ==============================================================================
# FIGURE 5: MLOps Quality & Drift Architecture
# ==============================================================================
def create_mlops_pipeline():
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#ffffff')

    ax.text(50, 96, "MLOPS DATA QUALITY, DRIFT MONITORING & RETRAINING PIPELINE", 
            ha='center', va='center', fontsize=14, fontweight='bold', color='#0f172a')
    ax.text(50, 92.5, "Automated Continuous Model Auditing, Statistical Testing, and Seamless Registry Updates", 
            ha='center', va='center', fontsize=9, color='#475569')

    boxes = [
        ("1. Data Ingestion Gate", "Schema conformance\nRange checks (dist/wt > 0)\nPass rate target >= 95%", 4, 60, 21, "#0284c7"),
        ("2. Statistical Drift", "KS-Test (Distance & Wt)\nChi-Square (Modal mix)\np-value < 0.05 threshold", 28, 60, 21, "#d97706"),
        ("3. Automated Trigger", "Missing rate > 15% OR\nStat drift detected\nLaunches retrain pipeline", 52, 60, 21, "#ef4444"),
        ("4. Retraining & Gate", "Re-fit competition suite\nValidate champion vs base\nModel registry update", 76, 60, 20, "#10b981"),
    ]

    for title, desc, x, y, w, col in boxes:
        card = patches.FancyBboxPatch((x, y), w, 24, boxstyle="round,pad=0.4,rounding_size=1",
                                     ec=col, fc="#ffffff", lw=1.3)
        ax.add_patch(card)
        ax.text(x + w/2, y + 18.5, title, ha='center', va='center', fontsize=8.5, fontweight='bold', color=col)
        ax.text(x + w/2, y + 9.5, desc, ha='center', va='center', fontsize=7.2, color='#334155', multialignment='center')

    for i in range(3):
        x1 = boxes[i][2] + boxes[i][4]
        x2 = boxes[i+1][2]
        ax.annotate('', xy=(x2, 72), xytext=(x1, 72),
                    arrowprops=dict(facecolor='#64748b', edgecolor='#64748b', width=1.5, headwidth=6))

    # Bottom Area: Drift Testing Details
    p_drift = patches.FancyBboxPatch((4, 6), 92, 48, boxstyle="round,pad=0.5,rounding_size=1.2",
                                    ec="#cbd5e1", fc="#f8fafc", lw=1)
    ax.add_patch(p_drift)
    ax.text(7, 50, "DRIFT DETECTION SPECIFICATIONS & CI/CD ORCHESTRATION", 
            fontsize=10.5, fontweight='bold', color="#0f172a")

    drift_items = [
        ("Two-Sample Kolmogorov-Smirnov Test (KS)", "Evaluates maximum distance between empirical CDFs of historical baseline vs incoming shipment batches for continuous features (DISTANCE_KM, WEIGHT_TONNES). Rejection criteria: p < 0.05."),
        ("Chi-Square Goodness-of-Fit Test", "Quantifies distributional shifts in categorical transport mode frequencies (Road, Air, Rail, Sea) vs expected baseline proportions. Detects stealth mode switching caused by supply chain disruptions."),
        ("Missingness Surge Monitor", "Calculates instantaneous missing data fraction across required shipment attributes. Flags data ingestion corruption if missing rate exceeds 15% critical tolerance."),
        ("CI/CD Workflow (.github/workflows/retrain.yml)", "Triggered on scheduled cron (weekly) or feature drift events. Executes model retraining pipeline, updates mlops/model_registry.json, and commits updated forecaster model artifacts.")
    ]

    for idx, (dtitle, ddesc) in enumerate(drift_items):
        y = 39 - idx * 10
        card = patches.FancyBboxPatch((6, y), 88, 8.2, boxstyle="round,pad=0.3,rounding_size=0.6",
                                     ec="#cbd5e1", fc="#ffffff", lw=0.8)
        ax.add_patch(card)
        ax.text(8.5, y + 5.2, dtitle, fontsize=8.0, fontweight='bold', color='#1e293b')
        ax.text(8.5, y + 2.0, ddesc, fontsize=6.8, color='#475569')

    plt.tight_layout()
    plt.savefig("docs/figures/fig5_mlops_drift_pipeline.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Created fig5_mlops_drift_pipeline.png")


# ==============================================================================
# FIGURE 6: Forecaster Leaderboard Performance Bar Chart
# ==============================================================================
def create_forecaster_chart():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=300)
    fig.patch.set_facecolor('#ffffff')

    models = [
        "Naive\nBaseline",
        "3-Week\nMoving Avg",
        "Holt\nSmoothing",
        "Ridge\nRegressor",
        "Random\nForest",
        "Champion\nEnsemble"
    ]
    mae_values = [37083.6, 29497.4, 30302.0, 36906.7, 31975.3, 23315.1]
    smape_values = [69.3, 61.2, 56.8, 76.8, 69.7, 51.4]
    colors = ['#94a3b8', '#38bdf8', '#06b6d4', '#a855f7', '#fbbf24', '#10b981']

    # Chart 1: MAE
    bars1 = ax1.bar(models, mae_values, color=colors, edgecolor='#0f172a', linewidth=0.8, width=0.6)
    ax1.set_title("Mean Absolute Error (MAE in kg CO2e) - Lower is Better", fontsize=9.5, fontweight='bold', pad=12)
    ax1.set_ylabel("MAE (kg CO2e)", fontsize=8.5)
    ax1.grid(axis='y', linestyle='--', alpha=0.5)
    ax1.set_axisbelow(True)

    for bar, val in zip(bars1, mae_values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 800, f"{val:,.0f}",
                 ha='center', va='bottom', fontsize=7.2, fontweight='bold')

    ax1.axhline(mae_values[0], color='#ef4444', linestyle=':', linewidth=1.2, label='Naive Baseline')
    ax1.legend(loc='upper right', fontsize=7.5)

    # Chart 2: sMAPE
    bars2 = ax2.bar(models, smape_values, color=colors, edgecolor='#0f172a', linewidth=0.8, width=0.6)
    ax2.set_title("Symmetric Mean Absolute Percentage Error (sMAPE %) - Lower is Better", fontsize=9.5, fontweight='bold', pad=12)
    ax2.set_ylabel("sMAPE (%)", fontsize=8.5)
    ax2.grid(axis='y', linestyle='--', alpha=0.5)
    ax2.set_axisbelow(True)

    for bar, val in zip(bars2, smape_values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.2, f"{val:.1f}%",
                 ha='center', va='bottom', fontsize=7.2, fontweight='bold')

    ax2.axhline(smape_values[0], color='#ef4444', linestyle=':', linewidth=1.2, label='Naive Baseline')
    ax2.legend(loc='upper right', fontsize=7.5)

    plt.suptitle("TIME-SERIES EMISSIONS FORECASTER EMPIRICAL BENCHMARK COMPARISON", 
                 fontsize=12, fontweight='bold', y=1.02, color='#0f172a')
    plt.tight_layout()
    plt.savefig("docs/figures/fig6_forecaster_benchmark_chart.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Created fig6_forecaster_benchmark_chart.png")


# ==============================================================================
# FIGURE 7: 12-Screen Navigation Flowchart
# ==============================================================================
def create_ui_flowchart():
    fig, ax = plt.subplots(figsize=(12, 7.0), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#ffffff')

    ax.text(50, 96, "CARBONWISE 12-SCREEN OPERATIONAL ECOSYSTEM & USER FLOW", 
            ha='center', va='center', fontsize=14, fontweight='bold', color='#0f172a')
    ax.text(50, 92.5, "Integrated Screen Hierarchy Categorized by Operational RBAC Personas", 
            ha='center', va='center', fontsize=9, color='#475569')

    # Persona 1: Logistics Planner
    p_log = patches.FancyBboxPatch((4, 52), 28, 36, boxstyle="round,pad=0.5,rounding_size=1",
                                   ec="#0284c7", fc="#f0f9ff", lw=1.5)
    ax.add_patch(p_log)
    ax.text(18, 84, "LOGISTICS PLANNER PERSONA", ha='center', va='center', fontsize=9, fontweight='bold', color='#0369a1')
    ax.text(18, 81.5, "Operational Execution & Modal Shifts", ha='center', va='center', fontsize=6.8, color='#64748b')

    log_screens = [
        ("Screen 1: Home Dashboard", "KPIs & High-Emission Hotspots"),
        ("Screen 2: Shipment Mgmt", "Ingestion & Auto-Imputation"),
        ("Screen 4: What-If Simulator", "Single & Fleet Scenario Modeling"),
        ("Screen 10: Trade-Offs & Alts", "TOPSIS Multi-Criteria Ranking"),
    ]
    for idx, (stitle, ssub) in enumerate(log_screens):
        sy = 74 - idx * 7.2
        scard = patches.FancyBboxPatch((6, sy), 24, 5.8, boxstyle="round,pad=0.2,rounding_size=0.6",
                                      ec="#bae6fd", fc="#ffffff", lw=0.8)
        ax.add_patch(scard)
        ax.text(7.5, sy + 3.8, stitle, fontsize=7.2, fontweight='bold', color='#0c4a6e')
        ax.text(7.5, sy + 1.6, ssub, fontsize=6.0, color='#475569')

    # Persona 2: Sustainability Auditor
    p_aud = patches.FancyBboxPatch((36, 52), 28, 36, boxstyle="round,pad=0.5,rounding_size=1",
                                   ec="#059669", fc="#ecfdf5", lw=1.5)
    ax.add_patch(p_aud)
    ax.text(50, 84, "SUSTAINABILITY AUDITOR", ha='center', va='center', fontsize=9, fontweight='bold', color='#047857')
    ax.text(50, 81.5, "ESG Assurance & Target Compliance", ha='center', va='center', fontsize=6.8, color='#64748b')

    aud_screens = [
        ("Screen 3: AI Anomaly Center", "Isolation Forest & Alert Register"),
        ("Screen 7: Supplier Intelligence", "Scorecards & ESG Rating Tiers"),
        ("Screen 8: Goals & Budget", "SBTi Targets & Knapsack Budget"),
        ("Screen 11: ESG Reports & Health", "Scope 3 Cat 4 GHG Disclosures"),
    ]
    for idx, (stitle, ssub) in enumerate(aud_screens):
        sy = 74 - idx * 7.2
        scard = patches.FancyBboxPatch((38, sy), 24, 5.8, boxstyle="round,pad=0.2,rounding_size=0.6",
                                      ec="#a7f3d0", fc="#ffffff", lw=0.8)
        ax.add_patch(scard)
        ax.text(39.5, sy + 3.8, stitle, fontsize=7.2, fontweight='bold', color='#064e3b')
        ax.text(39.5, sy + 1.6, ssub, fontsize=6.0, color='#475569')

    # Persona 3: Platform Admin / Data Scientist
    p_adm = patches.FancyBboxPatch((68, 52), 28, 36, boxstyle="round,pad=0.5,rounding_size=1",
                                   ec="#7c3aed", fc="#f5f3ff", lw=1.5)
    ax.add_patch(p_adm)
    ax.text(82, 84, "PLATFORM ADMIN & DATA SCIENTIST", ha='center', va='center', fontsize=9, fontweight='bold', color='#6d28d9')
    ax.text(82, 81.5, "ML Forecasting & System Governance", ha='center', va='center', fontsize=6.8, color='#64748b')

    adm_screens = [
        ("Screen 5: Forecaster Viewer", "Multi-Model Leaderboard & Retrain"),
        ("Screen 6: AI Chat Assistant", "Evidence Panel & Grounded RAG"),
        ("Screen 9: Action Register", "Approval Lifecycle & CO2 Tracking"),
        ("Screen 12: Audit & SAP Status", "Chat Logs & Cloud Connection"),
    ]
    for idx, (stitle, ssub) in enumerate(adm_screens):
        sy = 74 - idx * 7.2
        scard = patches.FancyBboxPatch((70, sy), 24, 5.8, boxstyle="round,pad=0.2,rounding_size=0.6",
                                      ec="#ddd6fe", fc="#ffffff", lw=0.8)
        ax.add_patch(scard)
        ax.text(71.5, sy + 3.8, stitle, fontsize=7.2, fontweight='bold', color='#4c1d95')
        ax.text(71.5, sy + 1.6, ssub, fontsize=6.0, color='#475569')

    # Central Data Exchange & Context Bus
    p_bus = patches.FancyBboxPatch((4, 8), 92, 38, boxstyle="round,pad=0.5,rounding_size=1",
                                   ec="#0f172a", fc="#f8fafc", lw=1.2)
    ax.add_patch(p_bus)
    ax.text(50, 41, "INTEGRATED SYSTEM DATA & ACTION DISPATCH BUS", 
            ha='center', va='center', fontsize=10, fontweight='bold', color='#0f172a')
    ax.text(50, 37.5, "Seamless Cross-Screen State Synchronization via SAP HANA Cloud & Local Database Abstraction", 
            ha='center', va='center', fontsize=7.5, color='#64748b')

    bus_actions = [
        ("Unified Master Data", "Suppliers, shipments, emission factors, and route distance tables"),
        ("Shared Session Context", "Agent context manager maintains entity state across chat and interactive screens"),
        ("Grounded Action Dispatch", "Recommendations from Screen 10 directly update Goal Tracker (Screen 8) and Action Register (Screen 9)"),
        ("Continuous Drift & Audit", "Every prediction and user feedback rating is stored in immutable audit trails")
    ]
    for idx, (btitle, bdesc) in enumerate(bus_actions):
        by = 28 - idx * 6.5
        bcard = patches.FancyBboxPatch((6, by), 88, 5.2, boxstyle="round,pad=0.2,rounding_size=0.5",
                                      ec="#e2e8f0", fc="#ffffff", lw=0.8)
        ax.add_patch(bcard)
        ax.text(8.5, by + 3.3, btitle, fontsize=7.8, fontweight='bold', color='#1e293b')
        ax.text(8.5, by + 1.3, bdesc, fontsize=6.8, color='#475569')

    plt.tight_layout()
    plt.savefig("docs/figures/fig7_ui_flow_navigation.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Created fig7_ui_flow_navigation.png")


if __name__ == "__main__":
    create_system_architecture()
    create_agent_workflow()
    create_forecaster_pipeline()
    create_topsis_optimization()
    create_mlops_pipeline()
    create_forecaster_chart()
    create_ui_flowchart()
    print("All architecture and evaluation figures generated successfully.")
