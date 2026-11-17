"""
CARBONWISE - Visual Design & System Architecture Implementation
ML-Assisted Supply-Chain Carbon Footprint Tracker on SAP HANA Cloud
Measure. Predict. Reduce.

Implements the 6 Core Screens specified in carbonwise_visual_design.pdf:
  Screen 1: Home Dashboard (Member 1)
  Screen 2: Shipment Management (Member 1)
  Screen 3: ML Predictions & Forecasts (Member 2)
  Screen 4: AI Assistant with Grounded Evidence Panel (Member 2)
  Screen 5: Alternative Recommendations & Trade-Offs (Member 2)
  Screen 6: Chat History, Audit Trail & Reports (Member 2)
"""

from datetime import datetime
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from agent.agent import agent_instance
from ml.estimator import estimator
from ml.forecaster import generate_future_forecasts, train_and_evaluate_forecaster
from mlops.drift_check import run_data_quality_check, run_drift_check
from mlops.retrain_pipeline import load_registry, run_pipeline
from src.db import db
from src.query_functions import (
    get_chat_logs,
    get_emissions_by_mode,
    get_emissions_by_supplier,
    get_forecasts,
    get_hotspots,
    get_shipments_with_emissions,
    update_chat_feedback,
)
from src.recommendations import compute_trade_offs, get_recommendation_summary

# -------------------------------------------------------------
# 1. Page Configuration & Visual Identity Theme
# -------------------------------------------------------------
st.set_page_config(
    page_title="CARBONWISE | Supply-Chain Carbon Tracker",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS adhering to Section 2 Visual Identity:
# Dark navy: #142D3B | Forest green: #23865C | Mint green: #79D6A3 | Light grey-green: #F1F5F4
st.markdown(
    """
    <style>
    /* Global font & background */
    .stApp {
        background-color: #F8FAFA;
        color: #142D3B;
    }
    
    /* Header & Branding */
    .brand-container {
        background: linear-gradient(135deg, #142D3B 0%, #1e4056 100%);
        padding: 20px 28px;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 24px;
        box-shadow: 0 4px 14px rgba(20, 45, 59, 0.12);
    }
    .brand-title {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: 1px;
        margin: 0;
        color: #FFFFFF;
    }
    .brand-tagline {
        color: #79D6A3;
        font-size: 1.05rem;
        font-weight: 600;
        margin-top: 4px;
    }
    .brand-sub {
        color: #E2E8F0;
        font-size: 0.85rem;
        margin-top: 2px;
    }

    /* KPI Cards */
    .kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #23865C;
        border-radius: 10px;
        padding: 18px 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.03);
    }
    .kpi-title {
        font-size: 0.82rem;
        font-weight: 700;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .kpi-value {
        font-size: 1.85rem;
        font-weight: 800;
        color: #142D3B;
        margin-top: 4px;
    }
    .kpi-subtitle {
        font-size: 0.8rem;
        color: #059669;
        font-weight: 600;
        margin-top: 4px;
    }

    /* Provenance Badges (Section 9 Requirement) */
    .badge-measured {
        background-color: #E0F2FE;
        color: #0369A1;
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
    }
    .badge-calculated {
        background-color: #DCFCE7;
        color: #15803D;
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
    }
    .badge-imputed {
        background-color: #FEF3C7;
        color: #B45309;
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
    }
    .badge-forecast {
        background-color: #F3E8FF;
        color: #7E22CE;
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
    }

    /* Evidence Panel for AI Grounding */
    .evidence-box {
        background-color: #F1F5F4;
        border-left: 4px solid #142D3B;
        border-radius: 6px;
        padding: 12px 16px;
        margin-top: 10px;
        font-size: 0.85rem;
    }

    /* Sidebar nav styling */
    .css-1d391kg {
        background-color: #142D3B !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------------------------------------------------
# 2. Header & Banner
# -------------------------------------------------------------
st.markdown(
    """
    <div class="brand-container">
        <div class="brand-title">🌱 CARBONWISE</div>
        <div class="brand-tagline">Measure. Predict. Reduce.</div>
        <div class="brand-sub">ML-Assisted Supply-Chain Carbon Footprint Tracker on SAP HANA Cloud</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -------------------------------------------------------------
# 3. Sidebar Navigation (The 6 Core Modules)
# -------------------------------------------------------------
st.sidebar.markdown("### 🧭 Navigation")
nav_choice = st.sidebar.radio(
    "Navigation Menu",
    [
        "Home Dashboard",
        "Shipment Management",
        "ML Predictions & Forecasts",
        "AI Assistant",
        "Alternative Recommendations",
        "Chat History & Reports",
    ],
    index=0,
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🏢 Platform Status")
db_status = "SAP HANA Cloud (Live)" if db.is_hana() else "Local Database (SQLite Fallback)"
st.sidebar.info(f"**Database:** {db_status}")
st.sidebar.caption(f"Refreshed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    <div style="font-size:0.78rem; color:#64748B;">
    <b>Team Split:</b><br>
    • <b>Member 1:</b> Data & Carbon Tracking<br>
    • <b>Member 2:</b> ML, RAG & AI Experience
    </div>
    """,
    unsafe_allow_html=True,
)


# =============================================================
# HOME DASHBOARD (Member 1)
# =============================================================
if nav_choice == "Home Dashboard":
    st.subheader("📊 Home Dashboard")
    st.caption("High-level visibility into shipment activity, carbon footprint, and primary emission drivers.")

    # Top KPI cards: total shipments, total emissions (kg CO2e), supplier count, and missing-value count
    hotspots = get_hotspots(top_n=5)
    by_mode = get_emissions_by_mode()
    by_supplier = get_emissions_by_supplier()

    # Query missing value count
    missing_df = db.query(
        "SELECT COUNT(*) FROM CARBON.SHIPMENTS WHERE DISTANCE_KM IS NULL OR WEIGHT_TONNES IS NULL OR FUEL_LITRES IS NULL"
    )
    missing_count = int(missing_df.iloc[0, 0]) if not missing_df.empty else 0

    total_shipments_df = db.query("SELECT COUNT(*) FROM CARBON.SHIPMENTS")
    total_shipments = int(total_shipments_df.iloc[0, 0]) if not total_shipments_df.empty else 500

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">Total Shipments</div>
                <div class="kpi-value">{total_shipments:,}</div>
                <div class="kpi-subtitle">Scope 3 Inbound Records</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        total_tonnes = hotspots["total_emissions_kg"] / 1000.0
        st.markdown(
            f"""
            <div class="kpi-card" style="border-left-color: #142D3B;">
                <div class="kpi-title">Total Emissions</div>
                <div class="kpi-value">{total_tonnes:,.1f} <span style="font-size:1.1rem; color:#64748B;">t CO2e</span></div>
                <div class="kpi-subtitle">Calculated via Official Factors</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-left-color: #79D6A3;">
                <div class="kpi-title">Active Suppliers</div>
                <div class="kpi-value">{len(by_supplier)}</div>
                <div class="kpi-subtitle">Global Sourcing Base</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-left-color: #D97706;">
                <div class="kpi-title">Missing-Value Count</div>
                <div class="kpi-value">{missing_count}</div>
                <div class="kpi-subtitle" style="color:#D97706;">Incomplete Input Records</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Main Visualizations
    col_chart1, col_chart2 = st.columns([1, 1])

    with col_chart1:
        st.markdown("#### Emissions by Transport Mode")
        if not by_mode.empty:
            # Color palette matching visual identity: Dark navy (#142D3B), Forest green (#23865C), Mint (#79D6A3), Amber (#D97706)
            mode_colors = {
                "Air": "#D97706",
                "Road": "#23865C",
                "Rail": "#79D6A3",
                "Sea": "#142D3B",
            }
            fig_mode = px.pie(
                by_mode,
                values="TOTAL_EMISSIONS_KG",
                names="TRANSPORT_MODE",
                color="TRANSPORT_MODE",
                color_discrete_map=mode_colors,
                hole=0.45,
            )
            fig_mode.update_traces(textposition="inside", textinfo="percent+label")
            fig_mode.update_layout(margin=dict(t=20, b=20, l=20, r=20), height=340)
            st.plotly_chart(fig_mode, use_container_width=True)

    with col_chart2:
        st.markdown("#### Top 5 Highest-Emission Suppliers")
        if not by_supplier.empty:
            top5 = by_supplier.head(5)
            fig_sup = px.bar(
                top5,
                x="TOTAL_EMISSIONS_KG",
                y="SUPPLIER_NAME",
                orientation="h",
                color="SUSTAINABILITY_RATING",
                color_discrete_map={"A": "#23865C", "B": "#79D6A3", "C": "#D97706"},
                labels={"TOTAL_EMISSIONS_KG": "Emissions (kg CO2e)", "SUPPLIER_NAME": "Supplier"},
            )
            fig_sup.update_layout(
                yaxis=dict(autorange="reversed"),
                margin=dict(t=20, b=20, l=20, r=20),
                height=340,
            )
            st.plotly_chart(fig_sup, use_container_width=True)

    # Emissions Over Time
    st.markdown("#### Emissions Over Time (Monthly Trend)")
    sql_monthly = """
        SELECT
            SUBSTR(S.SHIPMENT_DATE, 1, 7) AS MONTH_YEAR,
            ROUND(SUM(R.TOTAL_EMISSIONS_KG), 2) AS TOTAL_EMISSIONS_KG
        FROM CARBON.SHIPMENTS S
        JOIN CARBON.EMISSION_RESULTS R
          ON S.SHIPMENT_ID = R.SHIPMENT_ID
        WHERE S.SHIPMENT_DATE IS NOT NULL
        GROUP BY SUBSTR(S.SHIPMENT_DATE, 1, 7)
        ORDER BY MONTH_YEAR ASC
    """
    df_monthly = db.query(sql_monthly)
    if not df_monthly.empty:
        fig_time = px.line(
            df_monthly,
            x="MONTH_YEAR",
            y="TOTAL_EMISSIONS_KG",
            markers=True,
            line_shape="spline",
            labels={"MONTH_YEAR": "Month", "TOTAL_EMISSIONS_KG": "Total Emissions (kg CO2e)"},
        )
        fig_time.update_traces(line=dict(color="#142D3B", width=3), marker=dict(size=8, color="#23865C"))
        fig_time.update_layout(height=300, margin=dict(t=20, b=20, l=20, r=20))
        st.plotly_chart(fig_time, use_container_width=True)


# =============================================================
# SHIPMENT MANAGEMENT (Member 1)
# =============================================================
elif nav_choice == "Shipment Management":
    st.subheader("📦 Shipment Management")
    st.caption("Searchable and filterable shipment inventory with data provenance tracking.")

    # Filters row
    col_f1, col_f2, col_f3, col_f4 = st.columns(4)
    with col_f1:
        sup_filter = st.selectbox(
            "Filter Supplier",
            ["All"] + db.query("SELECT DISTINCT SUPPLIER_ID FROM CARBON.SHIPMENTS ORDER BY SUPPLIER_ID")["SUPPLIER_ID"].tolist(),
        )
    with col_f2:
        mode_filter = st.selectbox("Filter Transport Mode", ["All", "Road", "Rail", "Sea", "Air"])
    with col_f3:
        status_filter = st.selectbox("Data Completeness", ["All", "Complete Records Only", "Missing Values Only"])
    with col_f4:
        search_query = st.text_input("Search Shipment ID / City", "")

    # Build SQL
    sql_ship = """
        SELECT
            S.SHIPMENT_ID,
            S.SHIPMENT_DATE,
            S.SUPPLIER_ID,
            S.ORIGIN,
            S.DESTINATION,
            S.TRANSPORT_MODE,
            S.DISTANCE_KM,
            S.WEIGHT_TONNES,
            S.FUEL_LITRES,
            R.TOTAL_EMISSIONS_KG,
            R.CALCULATION_METHOD
        FROM CARBON.SHIPMENTS S
        LEFT JOIN CARBON.EMISSION_RESULTS R
          ON S.SHIPMENT_ID = R.SHIPMENT_ID
        WHERE 1=1
    """
    params = []
    if sup_filter != "All":
        sql_ship += " AND S.SUPPLIER_ID = ?"
        params.append(sup_filter)
    if mode_filter != "All":
        sql_ship += " AND S.TRANSPORT_MODE = ?"
        params.append(mode_filter)
    if status_filter == "Complete Records Only":
        sql_ship += " AND S.DISTANCE_KM IS NOT NULL AND S.WEIGHT_TONNES IS NOT NULL"
    elif status_filter == "Missing Values Only":
        sql_ship += " AND (S.DISTANCE_KM IS NULL OR S.WEIGHT_TONNES IS NULL OR S.FUEL_LITRES IS NULL)"
    if search_query:
        sql_ship += " AND (S.SHIPMENT_ID LIKE ? OR S.ORIGIN LIKE ? OR S.DESTINATION LIKE ?)"
        term = f"%{search_query}%"
        params.extend([term, term, term])

    sql_ship += " ORDER BY S.SHIPMENT_DATE DESC LIMIT 100"
    df_ship = db.query(sql_ship, tuple(params) if params else None)

    st.write(f"Showing **{len(df_ship)}** matching shipment records:")

    # Add Provenance tag column
    def get_provenance(row):
        if pd.isna(row["DISTANCE_KM"]) or pd.isna(row["WEIGHT_TONNES"]):
            return "⚠️ Incomplete (Requires ML)"
        elif pd.notna(row["TOTAL_EMISSIONS_KG"]):
            return "✓ Calculated (Standard Factor)"
        return "Measured"

    df_ship["PROVENANCE"] = df_ship.apply(get_provenance, axis=1)

    st.dataframe(
        df_ship[[
            "SHIPMENT_ID", "SHIPMENT_DATE", "SUPPLIER_ID", "ORIGIN", "DESTINATION",
            "TRANSPORT_MODE", "DISTANCE_KM", "WEIGHT_TONNES", "TOTAL_EMISSIONS_KG", "PROVENANCE"
        ]].rename(columns={
            "SHIPMENT_ID": "Shipment ID",
            "SHIPMENT_DATE": "Date",
            "SUPPLIER_ID": "Supplier",
            "ORIGIN": "Origin",
            "DESTINATION": "Destination",
            "TRANSPORT_MODE": "Mode",
            "DISTANCE_KM": "Distance (km)",
            "WEIGHT_TONNES": "Weight (t)",
            "TOTAL_EMISSIONS_KG": "Emissions (kg CO2e)",
            "PROVENANCE": "Data Provenance",
        }),
        use_container_width=True,
    )

    # Shipment Detail View (Section 4 Requirement)
    st.markdown("#### 🔍 Shipment Provenance Detail View")
    selected_sid = st.selectbox("Select Shipment ID to inspect calculation provenance:", df_ship["SHIPMENT_ID"].tolist())
    if selected_sid:
        s_row = df_ship[df_ship["SHIPMENT_ID"] == selected_sid].iloc[0]
        st.markdown(
            f"""
            <div class="evidence-box">
                <b>Shipment ID:</b> {s_row['SHIPMENT_ID']} &nbsp;|&nbsp; 
                <b>Route:</b> {s_row['ORIGIN']} ➔ {s_row['DESTINATION']} &nbsp;|&nbsp; 
                <b>Mode:</b> {s_row['TRANSPORT_MODE']} &nbsp;|&nbsp;
                <b>Status:</b> <span class="badge-calculated">{s_row['PROVENANCE']}</span><br><br>
                <b>Inputs:</b> Distance = <code>{s_row['DISTANCE_KM']} km</code>, Weight = <code>{s_row['WEIGHT_TONNES']} tonnes</code><br>
                <b>Calculation Formula:</b> <code>Distance (km) × Weight (tonnes) × Emission Factor = Total kg CO2e</code><br>
                <b>Persisted Result:</b> <code>{s_row['TOTAL_EMISSIONS_KG']} kg CO2e</code>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =============================================================
# ML PREDICTIONS & FORECASTS (Member 2)
# =============================================================
elif nav_choice == "ML Predictions & Forecasts":
    st.subheader("🔮 ML Predictions & Forecasts")
    st.caption("Machine Learning gap-filling for incomplete shipments and time-series forward projections.")

    sec_choice = st.radio("Select View:", ["Section A: Missing-Data ML Estimation", "Section B: Emissions Forecasting"], horizontal=True)

    if sec_choice == "Section A: Missing-Data ML Estimation":
        st.markdown("### Section A: Missing-Data Gap Filling")
        st.info("ℹ️ **Design Rule:** Estimates are clearly labelled as ML imputed; never presented as measured facts.")

        # Show incomplete shipment records with ML predictions
        sql_incomp = """
            SELECT
                SHIPMENT_ID,
                SUPPLIER_ID,
                ORIGIN,
                DESTINATION,
                TRANSPORT_MODE,
                DISTANCE_KM,
                WEIGHT_TONNES
            FROM CARBON.SHIPMENTS
            WHERE DISTANCE_KM IS NULL OR WEIGHT_TONNES IS NULL
            LIMIT 15
        """
        incomp_df = db.query(sql_incomp)

        if not incomp_df.empty:
            records = []
            for _, r in incomp_df.iterrows():
                missing_field = "Distance Absent" if pd.isna(r["DISTANCE_KM"]) else "Weight Absent"
                ml_est = estimator.predict_missing(r.to_dict())
                records.append({
                    "Shipment ID": r["SHIPMENT_ID"],
                    "Supplier": r["SUPPLIER_ID"],
                    "Mode": r["TRANSPORT_MODE"],
                    "Original Status": missing_field,
                    "ML Imputed Emissions": f"{ml_est:,.1f} kg CO2e",
                    "Model Version": "RandomForest-v1.0",
                    "Provenance": "ML Imputed (Estimate)",
                })

            st.dataframe(pd.DataFrame(records), use_container_width=True)

        st.markdown("#### Benchmark: Missing-Data Evaluation vs Average-Fill Baseline")
        eval_metrics = estimator.evaluate_at_missing_levels()
        if eval_metrics:
            m_rows = []
            for lvl, d in eval_metrics.items():
                m_rows.append({
                    "Missingness Level": lvl,
                    "Average-Fill Baseline MAE": f"{d['baseline_mae']} kg",
                    "Random Forest ML MAE": f"{d['ml_mae']} kg",
                    "RMSE Reduction": f"{d['baseline_rmse'] - d['ml_rmse']:,.1f} kg",
                    "R-Squared Score": d["ml_r2"],
                })
            st.dataframe(pd.DataFrame(m_rows), use_container_width=True)

    else:
        st.markdown("### Section B: Time-Series Emissions Forecasting")
        st.caption("Chronological time-based split evaluated against the Naive Baseline (next period = last period).")

        fc_res = train_and_evaluate_forecaster()
        b_m = fc_res["baseline_metrics"]
        m_m = fc_res["model_metrics"]

        # Evaluation metrics cards
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        col_m1.metric("Naive Baseline MAE", f"{b_m['MAE']:,.0f} kg")
        col_m2.metric("ML Forecaster MAE", f"{m_m['MAE']:,.0f} kg")
        col_m3.metric("MAPE", f"{m_m['MAPE_pct']}%")
        col_m4.metric("Split Standard", "Time-based (Non-random)")

        st.markdown("<br>", unsafe_allow_html=True)
        horizon = st.slider("Select Forecast Horizon (Months Ahead):", 1, 6, 4)

        if st.button("🚀 Re-calculate & Store Forward Forecasts"):
            generate_future_forecasts(periods=horizon, save_to_db=True)
            st.success(f"Generated {horizon} forecast periods with 90% confidence bands into CARBON.FORECASTS!")

        # Chart
        fc_df = get_forecasts(limit=horizon)
        hist_df = fc_res["last_known_data"]

        if not fc_df.empty:
            fc_df["PERIOD_START"] = pd.to_datetime(fc_df["PERIOD_START"])
            hist_df["PERIOD_START"] = pd.to_datetime(hist_df["PERIOD_START"])

            fig = go.Figure()
            # Historical
            fig.add_trace(go.Scatter(
                x=hist_df["PERIOD_START"],
                y=hist_df["TOTAL_EMISSIONS_KG"],
                mode="lines+markers",
                name="Historical Measured/Calculated",
                line=dict(color="#142D3B", width=3),
            ))
            # Forecast
            fig.add_trace(go.Scatter(
                x=fc_df["PERIOD_START"],
                y=fc_df["PREDICTED_KG"],
                mode="lines+markers",
                name="ML Predicted Forecast",
                line=dict(color="#23865C", width=3, dash="dash"),
            ))
            # 90% Upper and Lower bands
            fig.add_trace(go.Scatter(
                x=fc_df["PERIOD_START"],
                y=fc_df["UPPER_KG"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
            ))
            fig.add_trace(go.Scatter(
                x=fc_df["PERIOD_START"],
                y=fc_df["LOWER_KG"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(35, 134, 92, 0.2)",
                name="90% Prediction Interval",
            ))

            fig.update_layout(
                title="Historical Emissions & Future Projections with Prediction Intervals",
                xaxis_title="Period",
                yaxis_title="Total Emissions (kg CO2e)",
                hovermode="x unified",
                height=380,
            )
            st.plotly_chart(fig, use_container_width=True)


# =============================================================
# AI ASSISTANT (Member 2)
# =============================================================
elif nav_choice == "AI Assistant":
    st.subheader("🤖 AI Assistant")
    st.caption("Plain-language question answering backed by controlled database retrieval tools and feedback logging.")

    # Suggested Questions (Section 4 Requirement)
    st.markdown("**Suggested Quick Questions:**")
    col_q1, col_q2, col_q3 = st.columns(3)
    p_query = None
    if col_q1.button("🏢 Which supplier has the highest emissions?"):
        p_query = "Which supplier has the highest emissions?"
    if col_q2.button("📅 What were total emissions last month?"):
        p_query = "What were total emissions last month?"
    if col_q3.button("✈️ Which transport mode has the highest emissions?"):
        p_query = "Which transport mode has the highest emissions?"

    # Session State Chat History
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I am your **CARBONWISE AI Assistant**. I provide grounded answers about your Scope 3 "
                    "transport footprint, forecast future emissions, and evaluate cost/lead-time trade-offs. "
                    "How can I assist you today?"
                ),
                "tool_used": "system",
                "evidence": None,
                "log_id": None,
            }
        ]

    # Display History
    for idx, msg in enumerate(st.session_state.chat_messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("evidence"):
                with st.expander("🔍 Evidence & Retrieved Database Records"):
                    st.json(msg["evidence"])
            if msg.get("tool_used") and msg["tool_used"] != "system":
                st.caption(f"🔧 Tool: `{msg['tool_used']}` | Latency: `{msg.get('response_ms', 0)} ms`")

            # Feedback thumbs
            if msg["role"] == "assistant" and msg.get("log_id"):
                lid = msg["log_id"]
                fb1, fb2, fb_sp = st.columns([1, 1, 14])
                with fb1:
                    if st.button("👍", key=f"chat_up_{lid}_{idx}"):
                        update_chat_feedback(lid, 1)
                        st.toast("Feedback recorded: Helpful (+1)", icon="✅")
                with fb2:
                    if st.button("👎", key=f"chat_down_{lid}_{idx}"):
                        update_chat_feedback(lid, -1)
                        st.toast("Feedback recorded: Needs improvement (-1)", icon="⚠️")

    # Input Box
    user_q = st.chat_input("Ask a question about your supply-chain emissions...") or p_query

    if user_q:
        st.session_state.chat_messages.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving database records and generating grounded answer..."):
                res = agent_instance.execute_query(user_q)
                st.markdown(res["answer"])

                # Evidence Panel (Section 4 Requirement)
                with st.expander("🔍 Evidence & Retrieved Database Records"):
                    st.json(res["tool_output"])

                st.caption(f"🔧 Tool: `{res['tool_used']}` | Latency: `{res['response_ms']} ms`")

                st.session_state.chat_messages.append({
                    "role": "assistant",
                    "content": res["answer"],
                    "tool_used": res["tool_used"],
                    "evidence": res["tool_output"],
                    "response_ms": res["response_ms"],
                    "log_id": res["log_id"],
                })


# =============================================================
# ALTERNATIVE RECOMMENDATIONS (Member 2)
# =============================================================
elif nav_choice == "Alternative Recommendations":
    st.subheader("⚖️ Alternative Recommendations")
    st.caption("Multi-objective trade-off analysis: CO2 reduction vs cost impact vs lead-time delay.")

    st.markdown(
        """
        > **Design Rule:** Lower emissions frequently involve trade-offs in extra transit time or cost. 
        > This tool presents balanced options so logistics planners can make informed decisions.
        """
    )

    trade_offs = compute_trade_offs(mode_filter="Air", top_n=30)
    df_recs = pd.DataFrame(trade_offs)

    if not df_recs.empty:
        # Shipment Selector for side-by-side comparison (Section 4 Requirement)
        st.markdown("#### Compare Current Option with Eligible Alternatives")
        selected_shp = st.selectbox(
            "Select high-emission candidate shipment to evaluate:",
            df_recs["shipment_id"].unique().tolist(),
        )

        shp_opts = df_recs[df_recs["shipment_id"] == selected_shp]
        first_opt = shp_opts.iloc[0]

        comp_col1, comp_col2, comp_col3 = st.columns(3)
        with comp_col1:
            st.markdown(
                f"""
                <div class="kpi-card" style="border-left-color: #D97706;">
                    <div class="kpi-title">Current Baseline Option</div>
                    <div style="font-size:1.1rem; font-weight:700; margin-top:6px;">{first_opt['current_mode']} Freight</div>
                    <div style="font-size:0.85rem; color:#64748B;">Route: {first_opt['origin']} ➔ {first_opt['destination']}</div>
                    <hr style="margin:10px 0;">
                    <div>Emissions: <b>{first_opt['current_emissions_kg']:,.1f} kg CO2e</b></div>
                    <div>Transit Time: <b>1-2 days</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with comp_col2:
            st.markdown(
                f"""
                <div class="kpi-card" style="border-left-color: #23865C;">
                    <div class="kpi-title">Recommended Modal Shift</div>
                    <div style="font-size:1.1rem; font-weight:700; margin-top:6px; color:#23865C;">{first_opt['recommended_mode']} Freight</div>
                    <div style="font-size:0.85rem; color:#64748B;">Feasibility: <b>{first_opt['feasibility']}</b></div>
                    <hr style="margin:10px 0;">
                    <div>Emissions: <b>{first_opt['recommended_emissions_kg']:,.1f} kg CO2e</b></div>
                    <div>CO2 Saved: <b style="color:#059669;">-{first_opt['co2_saved_kg']:,.1f} kg ({first_opt['reduction_pct']}%)</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with comp_col3:
            cost_str = f"Saves INR {abs(first_opt['cost_delta_inr']):,.0f}" if first_opt['cost_delta_inr'] < 0 else f"+INR {first_opt['cost_delta_inr']:,.0f}"
            st.markdown(
                f"""
                <div class="kpi-card" style="border-left-color: #142D3B;">
                    <div class="kpi-title">Trade-Off Analysis</div>
                    <div style="font-size:1.1rem; font-weight:700; margin-top:6px;">Balance Check</div>
                    <div style="font-size:0.85rem; color:#64748B;">Cost vs Lead Time</div>
                    <hr style="margin:10px 0;">
                    <div>Cost Delta: <b>{cost_str}</b></div>
                    <div>Lead Time Delta: <b>+{first_opt['lead_time_delta_days']} extra days</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # Trade-Off Frontier Scatter
        fig_scatter = px.scatter(
            df_recs,
            x="lead_time_delta_days",
            y="co2_saved_kg",
            color="reduction_pct",
            size="weight_tonnes",
            hover_data=["shipment_id", "current_mode", "recommended_mode", "cost_delta_inr"],
            labels={
                "lead_time_delta_days": "Additional Lead Time (Days)",
                "co2_saved_kg": "Carbon Saved (kg CO2e)",
                "reduction_pct": "Reduction %",
            },
            title="Trade-Off Frontier: Carbon Reduction vs Transit Delay",
            color_continuous_scale="Viridis",
        )
        fig_scatter.update_layout(height=360)
        st.plotly_chart(fig_scatter, use_container_width=True)

        # Table
        st.markdown("#### Full Recommendation Portfolio")
        st.dataframe(
            df_recs[[
                "shipment_id", "origin", "destination", "current_mode", "recommended_mode",
                "co2_saved_kg", "reduction_pct", "cost_delta_inr", "lead_time_delta_days", "feasibility"
            ]].rename(columns={
                "shipment_id": "Shipment ID",
                "origin": "Origin",
                "destination": "Destination",
                "current_mode": "Current",
                "recommended_mode": "Alternative",
                "co2_saved_kg": "CO2 Saved (kg)",
                "reduction_pct": "Cut %",
                "cost_delta_inr": "Cost Delta (INR)",
                "lead_time_delta_days": "Delay (+Days)",
                "feasibility": "Feasibility",
            }),
            use_container_width=True,
        )


# =============================================================
# CHAT HISTORY & REPORTS (Member 2)
# =============================================================
elif nav_choice == "Chat History & Reports":
    st.subheader("📜 Chat History & Reports")
    st.caption("Audit trail of all natural language questions, tool calls, and user ratings stored in CARBON.CHAT_LOGS.")

    logs_df = get_chat_logs(limit=50)

    # Top summary metrics
    col_l1, col_l2, col_l3 = st.columns(3)
    with col_l1:
        st.metric("Total Logged Inquiries", len(logs_df))
    with col_l2:
        thumbs_up = int((logs_df["FEEDBACK"] == 1).sum()) if not logs_df.empty else 0
        st.metric("Positive Ratings (👍)", thumbs_up)
    with col_l3:
        avg_lat = round(logs_df["RESPONSE_MS"].mean(), 1) if not logs_df.empty else 0
        st.metric("Average Response Latency", f"{avg_lat} ms")

    st.markdown("<br>", unsafe_allow_html=True)

    if not logs_df.empty:
        # Table of history
        st.dataframe(
            logs_df[[
                "LOG_ID", "ASKED_AT", "QUESTION", "TOOL_USED", "RESPONSE_MS", "FEEDBACK"
            ]].rename(columns={
                "LOG_ID": "Log ID",
                "ASKED_AT": "Timestamp",
                "QUESTION": "Question",
                "TOOL_USED": "Tool Executed",
                "RESPONSE_MS": "Latency (ms)",
                "FEEDBACK": "Rating (+1 / -1)",
            }),
            use_container_width=True,
        )

        # Export report button (Section 4 Requirement)
        csv_bytes = logs_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export Chat History & Audit Log (CSV)",
            data=csv_bytes,
            file_name=f"carbonwise_chat_audit_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )
    else:
        st.info("No queries logged yet. Ask questions in AI Assistant to populate chat history.")

    st.markdown("---")
    st.markdown("#### 🛡️ MLOps System Health & Model Registry")
    col_ml1, col_ml2 = st.columns([1, 1])
    with col_ml1:
        st.markdown("**Feature Drift & Quality Status:**")
        st.json(run_drift_check())
    with col_ml2:
        st.markdown("**Model Version Registry (`model_registry.json`):**")
        st.json(load_registry())
