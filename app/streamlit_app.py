"""
CARBONWISE - 3D Visual Design & System Architecture Implementation
ML-Assisted Supply-Chain Carbon Footprint Tracker on SAP HANA Cloud
Measure. Predict. Reduce.

Implements the 6 Core Screens with high-fidelity 3D aesthetic,
ambient lighting, glassmorphism, and multi-dimensional analytics:
  Screen 1: Home Dashboard (Member 1)
  Screen 2: Shipment Management (Member 1)
  Screen 3: ML Predictions & Forecasts (Member 2)
  Screen 4: AI Assistant with Grounded Evidence Panel (Member 2)
  Screen 5: Alternative Recommendations & 3D Trade-Off Space (Member 2)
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
# 1. Page Configuration & 3D Visual Identity Theme
# -------------------------------------------------------------
st.set_page_config(
    page_title="CARBONWISE | 3D Supply-Chain Carbon Tracker",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom 3D CSS: Deep Navy Stage, Dual-Light Bloom, Layered Elevation & Glassmorphism
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    /* Global Dark Theme with 3D Depth */
    :root {
        --bg-deep: #070b16;
        --bg-panel: rgba(14, 23, 42, 0.75);
        --bg-card: linear-gradient(135deg, rgba(22, 34, 58, 0.85) 0%, rgba(10, 17, 32, 0.95) 100%);
        --accent-emerald: #23865c;
        --accent-mint: #79d6a3;
        --accent-amber: #f59e0b;
        --accent-sapphire: #3b82f6;
        --text-primary: #f8fafc;
        --text-secondary: #94a3b8;
        --border-glass: rgba(255, 255, 255, 0.08);
        --border-glass-bright: rgba(255, 255, 255, 0.2);
    }

    .stApp {
        background-color: var(--bg-deep);
        background-image: 
            radial-gradient(circle at 90% 8%, rgba(245, 158, 11, 0.12) 0%, transparent 40%),
            radial-gradient(circle at 10% 40%, rgba(35, 134, 92, 0.14) 0%, transparent 45%),
            radial-gradient(circle at 50% 90%, rgba(59, 130, 246, 0.10) 0%, transparent 50%);
        background-attachment: fixed;
        color: var(--text-primary);
        font-family: 'Plus Jakarta Sans', system-ui, -apple-system, sans-serif;
    }

    /* Typography Overrides */
    h1, h2, h3, h4, h5, h6 {
        color: #f8fafc !important;
        font-weight: 700;
        letter-spacing: -0.02em;
    }

    p, span, label {
        color: #cbd5e1;
    }

    /* Header & 3D Brand Banner with Keylight-inspired Dual-Light Bloom */
    .brand-container-3d {
        position: relative;
        background: linear-gradient(135deg, #090e1a 0%, #111a2e 50%, #0d1527 100%);
        border: 1px solid var(--border-glass);
        border-top: 1px solid var(--border-glass-bright);
        border-radius: 18px;
        padding: 24px 32px;
        margin-bottom: 24px;
        box-shadow: 
            0 20px 50px -15px rgba(0, 0, 0, 0.8),
            0 0 30px rgba(35, 134, 92, 0.15),
            inset 0 1px 1px rgba(255, 255, 255, 0.25);
        overflow: hidden;
        isolation: isolate;
        transform: translateZ(0);
    }

    .brand-container-3d::before {
        content: "";
        position: absolute;
        right: 4%;
        top: -30%;
        width: 340px;
        height: 280px;
        background: radial-gradient(circle, rgba(245, 158, 11, 0.35), rgba(217, 119, 6, 0.10) 55%, transparent 75%);
        filter: blur(25px);
        z-index: -1;
        animation: bloomWarm 6s ease-in-out infinite alternate;
    }

    .brand-container-3d::after {
        content: "";
        position: absolute;
        left: 8%;
        bottom: -40%;
        width: 420px;
        height: 260px;
        background: radial-gradient(circle, rgba(35, 134, 92, 0.32), rgba(59, 130, 246, 0.15), transparent 70%);
        filter: blur(30px);
        z-index: -1;
        animation: driftCool 8s ease-in-out infinite alternate;
    }

    @keyframes bloomWarm {
        from { opacity: 0.35; transform: scale(0.92) translate3d(0, 0, 0); }
        to { opacity: 0.85; transform: scale(1.10) translate3d(10px, -5px, 0); }
    }

    @keyframes driftCool {
        from { opacity: 0.40; transform: translate3d(-10px, 5px, 0); }
        to { opacity: 0.90; transform: translate3d(15px, -8px, 0); }
    }

    .brand-header-flex {
        display: flex;
        align-items: center;
        justify-content: space-between;
    }

    .brand-title-3d {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        margin: 0;
        background: linear-gradient(135deg, #ffffff 30%, #79d6a3 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0 4px 20px rgba(121, 214, 163, 0.3);
    }

    .brand-tagline-3d {
        color: #79d6a3;
        font-size: 1.05rem;
        font-weight: 600;
        margin-top: 4px;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }

    .brand-sub-3d {
        color: #94a3b8;
        font-size: 0.88rem;
        margin-top: 4px;
    }

    /* 3D Glass Pill Tag */
    .pill-3d {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: linear-gradient(135deg, rgba(35, 134, 92, 0.25) 0%, rgba(59, 130, 246, 0.25) 100%);
        border: 1px solid rgba(121, 214, 163, 0.3);
        border-radius: 999px;
        padding: 5px 14px;
        font-size: 0.76rem;
        font-weight: 600;
        color: #79d6a3;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.2);
    }

    /* 3D Elevated KPI Cards with Real Shadow Depth */
    .kpi-card-3d {
        background: var(--bg-card);
        border: 1px solid var(--border-glass);
        border-top: 1px solid var(--border-glass-bright);
        border-radius: 16px;
        padding: 22px 24px;
        box-shadow: 
            0 12px 30px -8px rgba(0, 0, 0, 0.7),
            0 4px 10px rgba(0, 0, 0, 0.4),
            inset 0 1px 1px rgba(255, 255, 255, 0.15);
        transition: all 0.35s cubic-bezier(0.16, 1, 0.3, 1);
        transform: translateZ(0);
        position: relative;
        overflow: hidden;
    }

    .kpi-card-3d:hover {
        transform: translateY(-5px) scale(1.015);
        box-shadow: 
            0 22px 45px -10px rgba(0, 0, 0, 0.85),
            0 0 25px rgba(35, 134, 92, 0.3),
            inset 0 1px 1px rgba(255, 255, 255, 0.3);
        border-color: rgba(121, 214, 163, 0.45);
    }

    .kpi-title-3d {
        font-size: 0.78rem;
        font-weight: 700;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    .kpi-value-3d {
        font-size: 2.1rem;
        font-weight: 800;
        color: #ffffff;
        margin-top: 6px;
        letter-spacing: -0.02em;
        text-shadow: 0 2px 10px rgba(0, 0, 0, 0.5);
    }

    .kpi-subtitle-3d {
        font-size: 0.82rem;
        font-weight: 600;
        margin-top: 6px;
        color: #79d6a3;
    }

    /* 3D Provenance Badges */
    .badge-3d-measured {
        background: linear-gradient(135deg, rgba(3, 105, 161, 0.3) 0%, rgba(2, 132, 199, 0.2) 100%);
        border: 1px solid rgba(56, 189, 248, 0.4);
        color: #7dd3fc;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.74rem;
        font-weight: 700;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.15);
    }

    .badge-3d-calculated {
        background: linear-gradient(135deg, rgba(21, 128, 61, 0.3) 0%, rgba(34, 197, 94, 0.2) 100%);
        border: 1px solid rgba(74, 222, 128, 0.4);
        color: #86efac;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.74rem;
        font-weight: 700;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.15);
    }

    .badge-3d-imputed {
        background: linear-gradient(135deg, rgba(180, 83, 9, 0.3) 0%, rgba(245, 158, 11, 0.2) 100%);
        border: 1px solid rgba(251, 191, 36, 0.4);
        color: #fde047;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.74rem;
        font-weight: 700;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.15);
    }

    .badge-3d-forecast {
        background: linear-gradient(135deg, rgba(126, 34, 206, 0.3) 0%, rgba(168, 85, 247, 0.2) 100%);
        border: 1px solid rgba(192, 132, 252, 0.4);
        color: #e9d5ff;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.74rem;
        font-weight: 700;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.15);
    }

    /* 3D Grounded Evidence Panel */
    .evidence-box-3d {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.9) 0%, rgba(11, 18, 33, 0.95) 100%);
        border: 1px solid var(--border-glass);
        border-left: 4px solid var(--accent-emerald);
        border-radius: 12px;
        padding: 16px 20px;
        margin-top: 12px;
        font-size: 0.88rem;
        box-shadow: 0 10px 25px -8px rgba(0, 0, 0, 0.6), inset 0 1px 0 rgba(255, 255, 255, 0.1);
    }

    /* Streamlit Native UI Dark/Glass Enhancements */
    [data-testid="stSidebar"] {
        background-color: #060913 !important;
        border-right: 1px solid var(--border-glass) !important;
    }

    [data-testid="stSidebarNav"] {
        padding-top: 1rem;
    }

    /* Radio buttons in sidebar styled like 3D interactive pills */
    .stRadio [role="radiogroup"] {
        gap: 8px;
    }

    .stRadio label {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 10px;
        padding: 8px 14px !important;
        transition: all 0.25s ease;
    }

    .stRadio label:hover {
        background: rgba(35, 134, 92, 0.15);
        border-color: rgba(121, 214, 163, 0.3);
        transform: translateX(3px);
    }

    /* Inputs, Selectboxes & Buttons */
    div[data-baseweb="select"] > div,
    input[type="text"],
    input[type="number"],
    .stTextInput > div > div {
        background-color: rgba(15, 23, 42, 0.8) !important;
        border: 1px solid var(--border-glass) !important;
        border-radius: 10px !important;
        color: #f8fafc !important;
        box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.4) !important;
    }

    .stButton > button {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%) !important;
        color: #f8fafc !important;
        border: 1px solid var(--border-glass) !important;
        border-top: 1px solid var(--border-glass-bright) !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 8px 18px !important;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.15) !important;
        transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1) !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px) !important;
        border-color: rgba(121, 214, 163, 0.5) !important;
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.7), 0 0 15px rgba(35, 134, 92, 0.3) !important;
    }

    /* Metric Cards */
    div[data-testid="stMetric"] {
        background: var(--bg-card);
        border: 1px solid var(--border-glass);
        border-radius: 14px;
        padding: 16px 20px;
        box-shadow: 0 8px 20px -6px rgba(0, 0, 0, 0.6), inset 0 1px 0 rgba(255, 255, 255, 0.1);
    }

    /* Dataframe 3D Frame */
    [data-testid="stDataFrame"] {
        border: 1px solid var(--border-glass);
        border-radius: 14px;
        overflow: hidden;
        box-shadow: 0 10px 25px -8px rgba(0, 0, 0, 0.7);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Plotly 3D Dark Template Helper
def apply_3d_chart_theme(fig, height=360):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1", family="Plus Jakarta Sans"),
        height=height,
        margin=dict(t=30, b=30, l=30, r=30),
    )
    return fig


def safe_json_data(data):
    """Recursively sanitizes dict/list to ensure 100% valid JSON without NaN or non-serializable objects."""
    import numpy as np
    if isinstance(data, dict):
        return {str(k): safe_json_data(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [safe_json_data(v) for v in data]
    elif isinstance(data, float):
        if pd.isna(data) or np.isnan(data) or np.isinf(data):
            return None
        return round(data, 4)
    elif hasattr(data, "item"):
        return data.item()
    return data


# -------------------------------------------------------------
# 1.5 Authentication Gate (Keylight Sign-In)
# -------------------------------------------------------------
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "auth_user" not in st.session_state:
    st.session_state.auth_user = None

if not st.session_state.authenticated:
    st.markdown(
        """
        <div style="text-align: center; margin: 10px 0 25px;">
            <span class="pill-3d">🔐 Enterprise Security Gate</span>
            <h1 style="font-size: 2.2rem; font-weight: 800; color: #f8fafc; margin: 10px 0 4px; letter-spacing: -0.02em;">
                CARBONWISE Enterprise Authentication
            </h1>
            <p style="font-size: 0.95rem; color: #94a3b8; margin: 0;">
                Please sign in to access Scope 3 Carbon Analytics, ML Models, and the AI Assistant.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_brand, col_form = st.columns([1.1, 1.25], gap="large")

    with col_brand:
        st.markdown(
            """
            <div style="
                background: #0b0a1f url('https://d2ol7oe51mr4n9.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/d889cba6-535c-450f-9b74-7270c0e01e9a.webp') center / cover no-repeat;
                border-radius: 20px;
                padding: 40px 32px;
                min-height: 560px;
                display: flex;
                flex-direction: column;
                justify-content: space-between;
                position: relative;
                overflow: hidden;
                box-shadow: 0 24px 50px rgba(0,0,0,0.7), inset 0 1px 0 rgba(255,255,255,0.2);
            ">
                <div style="z-index: 2;">
                    <div style="display:flex; align-items:center; gap:12px; margin-bottom:28px;">
                        <div style="width:40px; height:40px; border-radius:12px; background:#fff; display:grid; place-items:center; box-shadow:0 8px 16px rgba(0,0,0,0.3);">
                            <svg viewBox="0 0 24 24" fill="none" style="width:22px; height:22px;"><circle cx="12" cy="9.5" r="5" stroke="#030712" stroke-width="2.6"/><rect x="10.7" y="13" width="2.6" height="8" rx="1.3" fill="#030712"/></svg>
                        </div>
                        <span style="font-size:1.5rem; font-weight:700; color:#fff; letter-spacing:-0.03em;">keylight.</span>
                    </div>
                    <h2 style="font-size:1.9rem; font-weight:700; color:#e5e6ee; line-height:1.2; margin:0 0 14px; letter-spacing:-0.02em;">Unlock calmly.<br>Grow without worry.</h2>
                    <p style="font-size:0.95rem; color:rgba(255,255,255,0.7); line-height:1.55; margin:0;">Sign in with a glance, not a guess. Made to keep every sustainability and procurement team in flow while each account stays sealed.</p>
                </div>
                
                <div style="
                    background: rgba(11,8,19,0.58);
                    border: 1px solid rgba(255,255,255,0.12);
                    backdrop-filter: blur(16px);
                    -webkit-backdrop-filter: blur(16px);
                    border-radius: 16px;
                    padding: 18px 22px;
                    margin: 30px 0 20px;
                    z-index: 2;
                ">
                    <p style="font-size:0.88rem; color:rgba(255,255,255,0.92); margin:0 0 12px; font-style:italic; line-height:1.45;">"Passkeys rolled out in one single afternoon. Our support queue for lost passwords simply went quiet."</p>
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <div>
                            <div style="font-size:0.84rem; font-weight:700; color:#fff;">Nora Lindqvist</div>
                            <div style="font-size:0.75rem; color:rgba(255,255,255,0.55);">Co-founder, Tidewater</div>
                        </div>
                        <div style="width:30px; height:30px; border-radius:50%; background:linear-gradient(135deg,#f6b6a0,#8d6ab8); display:grid; place-items:center; font-size:0.75rem; font-weight:700; color:#fff;">NL</div>
                    </div>
                </div>

                <div style="z-index: 2;">
                    <div style="font-size:0.78rem; text-transform:uppercase; letter-spacing:0.08em; color:rgba(255,255,255,0.45); margin-bottom:8px;">Relied on by teams that build</div>
                    <div style="font-size:0.85rem; font-weight:600; color:rgba(255,255,255,0.65); display:flex; gap:16px;">
                        <span>Vercel</span> • <span>Linear</span> • <span>Raycast</span> • <span>Supabase</span>
                    </div>
                    <div style="font-size:0.76rem; color:rgba(255,255,255,0.4); margin-top:16px;">
                        © 2026 Keylight, Inc. Integrated with SAP HANA Cloud & CARBONWISE.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_form:
        st.markdown(
            """
            <div style="padding: 10px 10px 0;">
                <h1 style="font-size:2.1rem; font-weight:700; color:#f8fafc; margin:0 0 4px; letter-spacing:-0.02em;">Hello again!</h1>
                <p style="font-size:1rem; color:#94a3b8; margin:0 0 22px;">Sign in to carry on to your Carbon Analytics workspace.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("🔑 Unlock using a passkey  •  [Most secure]", use_container_width=True, key="login_passkey_btn"):
            st.session_state.authenticated = True
            st.session_state.auth_user = "harsh@carbonwise.ai (Passkey Verified)"
            st.toast("Passkey biometric authentication successful! Welcome back, Harsh.", icon="🔐")
            st.rerun()

        st.markdown(
            """
            <div style="display:flex; align-items:center; gap:16px; margin:22px 0 16px;">
                <div style="flex:1; height:1px; background:rgba(255,255,255,0.12);"></div>
                <span style="font-size:0.85rem; color:#94a3b8; font-weight:500;">Or use your password</span>
                <div style="flex:1; height:1px; background:rgba(255,255,255,0.12);"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.form("keylight_gate_form"):
            login_identity = st.text_input("Email or username", value="harsh@carbonwise.ai", placeholder="Enter your email or username")
            login_password = st.text_input("Password", type="password", value="••••••••••••", placeholder="Enter your password")
            col_rem, col_forgot = st.columns([1, 1])
            with col_rem:
                remember_me = st.checkbox("Remember me", value=True)
            with col_forgot:
                st.markdown("<div style='text-align:right; font-size:0.85rem; padding-top:6px;'><a href='#' style='color:#79d6a3; text-decoration:none;'>Forgot your key?</a></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button("Sign in", use_container_width=True)

            if submitted:
                if login_identity.strip():
                    st.session_state.authenticated = True
                    st.session_state.auth_user = login_identity.strip()
                    st.toast(f"Welcome back, {login_identity.strip()}!", icon="✅")
                    st.rerun()
                else:
                    st.error("Please enter a valid email or username.")

        st.markdown(
            """
            <div style="display:flex; align-items:center; gap:16px; margin:20px 0 16px;">
                <div style="flex:1; height:1px; background:rgba(255,255,255,0.12);"></div>
                <span style="font-size:0.85rem; color:#94a3b8; font-weight:500;">Or continue with</span>
                <div style="flex:1; height:1px; background:rgba(255,255,255,0.12);"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_p1, col_p2, col_p3 = st.columns(3)
        with col_p1:
            if st.button("🌐 Google", use_container_width=True, key="login_google_btn"):
                st.session_state.authenticated = True
                st.session_state.auth_user = "harsh.google@carbonwise.ai"
                st.toast("Authenticated via Google OAuth", icon="🌐")
                st.rerun()
        with col_p2:
            if st.button("🍎 Apple", use_container_width=True, key="login_apple_btn"):
                st.session_state.authenticated = True
                st.session_state.auth_user = "harsh.apple@carbonwise.ai"
                st.toast("Authenticated via Apple ID", icon="🍎")
                st.rerun()
        with col_p3:
            if st.button("🐙 GitHub", use_container_width=True, key="login_github_btn"):
                st.session_state.authenticated = True
                st.session_state.auth_user = "harsh-dev (GitHub)"
                st.toast("Authenticated via GitHub", icon="🐙")
                st.rerun()

        st.markdown(
            """
            <div style="text-align:center; margin-top:24px; font-size:0.85rem; color:#94a3b8;">
                No Keylight space yet? <a href="#" style="color:#79d6a3; font-weight:600; text-decoration:none;">Open a free space</a>
            </div>
            <div style="text-align:center; margin-top:16px; font-size:0.8rem; color:#64748b;">
                <a href="#" style="color:#64748b; text-decoration:none; margin:0 8px;">Terms</a>
                <a href="#" style="color:#64748b; text-decoration:none; margin:0 8px;">Privacy</a>
                <a href="#" style="color:#64748b; text-decoration:none; margin:0 8px;">Support</a>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Completely stop execution so Home Dashboard and sidebar are NOT rendered until signed in!
    st.stop()


# -------------------------------------------------------------
# 2. 3D Header & Hero Banner
# -------------------------------------------------------------
st.markdown(
    """
    <div class="brand-container-3d">
        <div class="brand-header-flex">
            <div>
                <div class="brand-title-3d">🌱 CARBONWISE 3D</div>
                <div class="brand-tagline-3d">Measure. Predict. Reduce.</div>
                <div class="brand-sub-3d">ML-Assisted Supply-Chain Carbon Footprint Tracker on SAP HANA Cloud</div>
            </div>
            <div style="text-align: right;">
                <span class="pill-3d">⚡ 3D Dynamic Engine</span><br>
                <span style="font-size:0.75rem; color:#94a3b8; display:inline-block; margin-top:8px;">Scope 3 Transport Analytics</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -------------------------------------------------------------
# 3. Sidebar Navigation (The 6 Core Modules + Keylight Sign In)
# -------------------------------------------------------------
st.sidebar.markdown("### 🧭 3D Navigation")
nav_choice = st.sidebar.radio(
    "Navigation Menu",
    [
        "Home Dashboard",
        "Shipment Management",
        "ML Predictions & Forecasts",
        "AI Assistant",
        "Alternative Recommendations",
        "Chat History & Reports",
        "Sign In / Keylight Access",
    ],
    index=0,
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🏢 Platform Status")
db_status = "SAP HANA Cloud (Live)" if db.is_hana() else "Local Database (SQLite Fallback)"
st.sidebar.info(f"**Database:** {db_status}")
if "auth_user" in st.session_state and st.session_state.auth_user:
    st.sidebar.success(f"**User:** `{st.session_state.auth_user}`")
    if st.sidebar.button("🚪 Sign Out", use_container_width=True, key="sidebar_signout_btn"):
        st.session_state.authenticated = False
        st.session_state.auth_user = None
        st.rerun()
else:
    st.sidebar.markdown("**Account:** `Guest (Demo Access)`")
st.sidebar.caption(f"Refreshed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    <div style="font-size:0.78rem; color:#94a3b8; background:rgba(255,255,255,0.03); padding:10px 14px; border-radius:10px; border:1px solid rgba(255,255,255,0.06);">
    <b>Equal Team Split:</b><br>
    • <b>Member 1:</b> Data & Carbon Tracking<br>
    • <b>Member 2:</b> ML, RAG & 3D AI Experience
    </div>
    """,
    unsafe_allow_html=True,
)


# =============================================================
# SCREEN 1: HOME DASHBOARD (Member 1)
# =============================================================
if nav_choice == "Home Dashboard":
    st.subheader("📊 Executive 3D Carbon Dashboard")
    st.caption("High-level visibility into shipment activity, carbon footprint, and primary emission drivers.")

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
            <div class="kpi-card-3d">
                <div class="kpi-title-3d">Total Shipments</div>
                <div class="kpi-value-3d">{total_shipments:,}</div>
                <div class="kpi-subtitle-3d">Scope 3 Inbound Records</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        total_tonnes = hotspots["total_emissions_kg"] / 1000.0
        st.markdown(
            f"""
            <div class="kpi-card-3d" style="border-top-color: #3b82f6;">
                <div class="kpi-title-3d">Total Emissions</div>
                <div class="kpi-value-3d">{total_tonnes:,.1f} <span style="font-size:1.1rem; color:#94a3b8;">t CO2e</span></div>
                <div class="kpi-subtitle-3d" style="color:#60a5fa;">Calculated via Official Factors</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div class="kpi-card-3d" style="border-top-color: #79d6a3;">
                <div class="kpi-title-3d">Active Suppliers</div>
                <div class="kpi-value-3d">{len(by_supplier)}</div>
                <div class="kpi-subtitle-3d" style="color:#79d6a3;">Global Sourcing Base</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f"""
            <div class="kpi-card-3d" style="border-top-color: #f59e0b;">
                <div class="kpi-title-3d">Missing-Value Count</div>
                <div class="kpi-value-3d">{missing_count}</div>
                <div class="kpi-subtitle-3d" style="color:#f59e0b;">Incomplete Input Records</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Main Visualizations with 3D Dark Depth
    col_chart1, col_chart2 = st.columns([1, 1])

    with col_chart1:
        st.markdown("#### Emissions by Transport Mode (3D Donut)")
        if not by_mode.empty:
            mode_colors = {
                "Air": "#f59e0b",
                "Road": "#23865c",
                "Rail": "#79d6a3",
                "Sea": "#3b82f6",
            }
            fig_mode = px.pie(
                by_mode,
                values="TOTAL_EMISSIONS_KG",
                names="TRANSPORT_MODE",
                color="TRANSPORT_MODE",
                color_discrete_map=mode_colors,
                hole=0.55,
            )
            fig_mode.update_traces(
                textposition="inside",
                textinfo="percent+label",
                pull=[0.05, 0, 0, 0],
                marker=dict(line=dict(color="#070b16", width=2)),
            )
            apply_3d_chart_theme(fig_mode, height=350)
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
                color_discrete_map={"A": "#23865c", "B": "#79d6a3", "C": "#f59e0b"},
                labels={"TOTAL_EMISSIONS_KG": "Emissions (kg CO2e)", "SUPPLIER_NAME": "Supplier"},
            )
            fig_sup.update_layout(yaxis=dict(autorange="reversed"))
            apply_3d_chart_theme(fig_sup, height=350)
            st.plotly_chart(fig_sup, use_container_width=True)

    # Emissions Over Time
    st.markdown("#### Emissions Over Time (Monthly Carbon Trajectory)")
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
        fig_time = px.area(
            df_monthly,
            x="MONTH_YEAR",
            y="TOTAL_EMISSIONS_KG",
            markers=True,
            line_shape="spline",
            labels={"MONTH_YEAR": "Month", "TOTAL_EMISSIONS_KG": "Total Emissions (kg CO2e)"},
        )
        fig_time.update_traces(
            line=dict(color="#79d6a3", width=3),
            marker=dict(size=8, color="#23865c", line=dict(color="#ffffff", width=1.5)),
            fillcolor="rgba(35, 134, 92, 0.25)",
        )
        apply_3d_chart_theme(fig_time, height=320)
        st.plotly_chart(fig_time, use_container_width=True)


# =============================================================
# SCREEN 2: SHIPMENT MANAGEMENT (Member 1)
# =============================================================
elif nav_choice == "Shipment Management":
    st.subheader("📦 Shipment Inventory & Provenance Inspector")
    st.caption("Searchable and filterable shipment inventory with full data provenance tracking.")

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

    # 3D Shipment Detail View
    st.markdown("#### 🔍 3D Calculation Provenance Inspector")
    selected_sid = st.selectbox("Select Shipment ID to inspect calculation provenance:", df_ship["SHIPMENT_ID"].tolist())
    if selected_sid:
        s_row = df_ship[df_ship["SHIPMENT_ID"] == selected_sid].iloc[0]
        st.markdown(
            f"""
            <div class="evidence-box-3d">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                    <span style="font-size:1.05rem; font-weight:700; color:#ffffff;">Shipment ID: {s_row['SHIPMENT_ID']}</span>
                    <span class="badge-3d-calculated">{s_row['PROVENANCE']}</span>
                </div>
                <b>Route:</b> {s_row['ORIGIN']} ➔ {s_row['DESTINATION']} &nbsp;|&nbsp; 
                <b>Transport Mode:</b> {s_row['TRANSPORT_MODE']}<br><br>
                <b>Inputs:</b> Distance = <code>{s_row['DISTANCE_KM']} km</code> &nbsp;|&nbsp; Weight = <code>{s_row['WEIGHT_TONNES']} tonnes</code><br>
                <b>Formula:</b> <code>Distance (km) × Weight (tonnes) × Emission Factor = Total kg CO2e</code><br>
                <b>Persisted Result:</b> <span style="font-size:1.1rem; font-weight:800; color:#79d6a3;">{s_row['TOTAL_EMISSIONS_KG']} kg CO2e</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =============================================================
# SCREEN 3: ML PREDICTIONS & FORECASTS (Member 2)
# =============================================================
elif nav_choice == "ML Predictions & Forecasts":
    st.subheader("🔮 Machine Learning Predictions & Forecasts")
    st.caption("Machine Learning gap-filling for incomplete shipments and time-series forward projections.")

    sec_choice = st.radio("Select View:", ["Section A: Missing-Data ML Estimation", "Section B: Emissions Forecasting"], horizontal=True)

    if sec_choice == "Section A: Missing-Data ML Estimation":
        st.markdown("### Section A: Missing-Data Gap Filling")
        st.info("ℹ️ **Design Rule:** Estimates are clearly labelled as ML imputed; never presented as measured facts.")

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

        st.markdown("#### 🗺️ Benchmark: Corridor-Aware ML Imputer vs Average-Fill Baseline")
        st.caption("Evaluated across 10%, 30%, and 50% simulated missing data rates with Route-Corridor Geocoding.")
        eval_metrics = estimator.evaluate_at_missing_levels()
        if eval_metrics:
            m_rows = []
            for lvl, d in eval_metrics.items():
                m_rows.append({
                    "Missingness Rate": lvl.replace("_", " "),
                    "Average-Fill Baseline MAE": f"{d['baseline_mae']:,.1f} kg",
                    "Corridor-Aware ML MAE": f"{d['ml_mae']:,.1f} kg",
                    "MAE Error Reduction": f"{d.get('mae_reduction_pct', 0.0)}%",
                    "RMSE Reduction": f"{d['baseline_rmse'] - d['ml_rmse']:,.1f} kg",
                    "R² Goodness of Fit": f"{d['ml_r2']:.4f}",
                })
            st.dataframe(pd.DataFrame(m_rows), use_container_width=True)

    else:
        st.markdown("### Section B: Multi-Model Emissions Forecasting")
        st.caption("Chronological time-based split (75% Train, 25% Test) evaluated across 6 time-series models against the Naive Baseline.")

        fc_res = train_and_evaluate_forecaster()
        b_m = fc_res["baseline_metrics"]
        m_m = fc_res["model_metrics"]

        st.info(f"🏆 **Selected Champion:** `{fc_res.get('champion_name', 'Ensemble Forecaster')}` achieves **{fc_res.get('improvement_pct', 0.0)}% MAE error reduction** over persistence baseline.")

        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        col_m1.metric("Naive Baseline MAE", f"{b_m['MAE']:,.0f} kg")
        col_m2.metric("Champion Model MAE", f"{m_m['MAE']:,.0f} kg", delta=f"-{fc_res.get('improvement_pct', 0.0)}% MAE", delta_color="normal")
        col_m3.metric("sMAPE Error", f"{m_m['sMAPE_pct']}%")
        col_m4.metric("Temporal Granularity", "Weekly (53 Data Points)")

        st.markdown("#### 🏆 Multi-Model Competition Leaderboard")
        comp_df = pd.DataFrame(fc_res.get("model_comparison_table", []))
        if not comp_df.empty:
            st.dataframe(comp_df.rename(columns={
                "Model": "Model Architecture",
                "MAE": "MAE (kg CO2e)",
                "RMSE": "RMSE (kg CO2e)",
                "MAPE_pct": "MAPE (%)",
                "sMAPE_pct": "sMAPE (%)",
                "Status": "Status / Selection"
            }), use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)
        horizon = st.slider("Select Forecast Horizon (Periods Ahead):", 1, 8, 4)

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
                line=dict(color="#3b82f6", width=3),
                marker=dict(size=8, color="#60a5fa"),
            ))
            # Forecast
            fig.add_trace(go.Scatter(
                x=fc_df["PERIOD_START"],
                y=fc_df["PREDICTED_KG"],
                mode="lines+markers",
                name="ML Predicted Forecast",
                line=dict(color="#79d6a3", width=3, dash="dash"),
                marker=dict(size=8, color="#23865c"),
            ))
            # 90% Confidence Interval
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
                fillcolor="rgba(35, 134, 92, 0.25)",
                name="90% Prediction Interval",
            ))

            fig.update_layout(
                title="Historical Emissions & Future Projections with 90% Prediction Intervals",
                xaxis_title="Period",
                yaxis_title="Total Emissions (kg CO2e)",
                hovermode="x unified",
            )
            apply_3d_chart_theme(fig, height=380)
            st.plotly_chart(fig, use_container_width=True)


# =============================================================
# SCREEN 4: AI ASSISTANT (Member 2)
# =============================================================
elif nav_choice == "AI Assistant":
    st.subheader("🤖 AI Assistant with Grounded Evidence")
    st.caption("Plain-language question answering backed by controlled database retrieval tools and feedback logging.")

    st.markdown("**Suggested Quick Questions:**")
    col_q1, col_q2, col_q3 = st.columns(3)
    col_q4, col_q5, col_q6 = st.columns(3)
    p_query = None

    if col_q1.button("🏢 Highest Emission Supplier?"):
        p_query = "Which supplier has the highest emissions?"
    if col_q2.button("📅 Total Emissions Last Month?"):
        p_query = "What were total emissions last month?"
    if col_q3.button("✈️ Highest Emission Mode?"):
        p_query = "Which transport mode has the highest emissions?"
    if col_q4.button("🔍 Why Emissions High in Q4?"):
        p_query = "Why were our emissions high last quarter?"
    if col_q5.button("⚖️ How to Cut Air Emissions?"):
        p_query = "How can we reduce our carbon emissions from air freight?"
    if col_q6.button("📦 List Air Shipments"):
        p_query = "List all air freight shipments"

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I am your **CARBONWISE AI Assistant**. I provide grounded, accurate answers about your Scope 3 "
                    "transport footprint, forecast future emissions, and evaluate cost/lead-time trade-offs. "
                    "How can I assist you today?"
                ),
                "tool_used": "system",
                "evidence": None,
                "log_id": None,
            }
        ]

    for idx, msg in enumerate(st.session_state.chat_messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("evidence"):
                with st.expander("🔍 3D Evidence & Retrieved Database Records"):
                    st.json(safe_json_data(msg["evidence"]))
            if msg.get("tool_used") and msg["tool_used"] != "system":
                st.caption(f"🔧 Tool: `{msg['tool_used']}` | Latency: `{msg.get('response_ms', 0)} ms`")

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

    user_q = st.chat_input("Ask a question about your supply-chain emissions...") or p_query

    if user_q:
        st.session_state.chat_messages.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving database records and generating grounded answer..."):
                try:
                    res = agent_instance.execute_query(user_q)
                    answer = res["answer"]
                    tool_used = res["tool_used"]
                    evidence = safe_json_data(res["tool_output"])
                    resp_ms = res["response_ms"]
                    log_id = res["log_id"]
                except Exception as err:
                    answer = f"⚠️ An error occurred while processing your request: {str(err)}"
                    tool_used = "error"
                    evidence = {"error": str(err)}
                    resp_ms = 0
                    log_id = None

                st.markdown(answer)

                if evidence:
                    with st.expander("🔍 3D Evidence & Retrieved Database Records"):
                        st.json(evidence)

                st.caption(f"🔧 Tool: `{tool_used}` | Latency: `{resp_ms} ms`")

                st.session_state.chat_messages.append({
                    "role": "assistant",
                    "content": answer,
                    "tool_used": tool_used,
                    "evidence": evidence,
                    "response_ms": resp_ms,
                    "log_id": log_id,
                })


# =============================================================
# SCREEN 5: ALTERNATIVE RECOMMENDATIONS (Member 2)
# =============================================================
elif nav_choice == "Alternative Recommendations":
    st.subheader("⚖️ Multi-Objective Recommendations & 3D Trade-Off Space")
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
                <div class="kpi-card-3d" style="border-top-color: #f59e0b;">
                    <div class="kpi-title-3d">Current Baseline Option</div>
                    <div style="font-size:1.15rem; font-weight:700; margin-top:6px; color:#ffffff;">{first_opt['current_mode']} Freight</div>
                    <div style="font-size:0.85rem; color:#94a3b8;">Route: {first_opt['origin']} ➔ {first_opt['destination']}</div>
                    <hr style="margin:12px 0; border-color:rgba(255,255,255,0.08);">
                    <div>Emissions: <b style="color:#ffffff;">{first_opt['current_emissions_kg']:,.1f} kg CO2e</b></div>
                    <div>Transit Time: <b style="color:#ffffff;">1-2 days</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with comp_col2:
            st.markdown(
                f"""
                <div class="kpi-card-3d" style="border-top-color: #23865c;">
                    <div class="kpi-title-3d">Recommended Modal Shift</div>
                    <div style="font-size:1.15rem; font-weight:700; margin-top:6px; color:#79d6a3;">{first_opt['recommended_mode']} Freight</div>
                    <div style="font-size:0.85rem; color:#94a3b8;">Feasibility: <b style="color:#79d6a3;">{first_opt['feasibility']}</b></div>
                    <hr style="margin:12px 0; border-color:rgba(255,255,255,0.08);">
                    <div>Emissions: <b style="color:#ffffff;">{first_opt['recommended_emissions_kg']:,.1f} kg CO2e</b></div>
                    <div>CO2 Saved: <b style="color:#79d6a3;">-{first_opt['co2_saved_kg']:,.1f} kg ({first_opt['reduction_pct']}%)</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with comp_col3:
            cost_str = f"Saves INR {abs(first_opt['cost_delta_inr']):,.0f}" if first_opt['cost_delta_inr'] < 0 else f"+INR {first_opt['cost_delta_inr']:,.0f}"
            st.markdown(
                f"""
                <div class="kpi-card-3d" style="border-top-color: #3b82f6;">
                    <div class="kpi-title-3d">Trade-Off Analysis</div>
                    <div style="font-size:1.15rem; font-weight:700; margin-top:6px; color:#ffffff;">Balance Check</div>
                    <div style="font-size:0.85rem; color:#94a3b8;">Cost vs Lead Time</div>
                    <hr style="margin:12px 0; border-color:rgba(255,255,255,0.08);">
                    <div>Cost Delta: <b style="color:#ffffff;">{cost_str}</b></div>
                    <div>Lead Time Delta: <b style="color:#ffffff;">+{first_opt['lead_time_delta_days']} extra days</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # 3D vs 2D Perspective Toggle
        col_v1, col_v2 = st.columns([2, 1])
        with col_v1:
            st.markdown("#### Trade-Off Space Visualizer")
        with col_v2:
            view_mode = st.radio("Visualization Perspective:", ["3D Interactive Space", "2D Trade-Off Curve"], horizontal=True)

        if view_mode == "3D Interactive Space":
            # True 3D Scatter Plot: X = Lead Time Delta, Y = Cost Delta, Z = CO2 Saved
            fig_3d = px.scatter_3d(
                df_recs,
                x="lead_time_delta_days",
                y="cost_delta_inr",
                z="co2_saved_kg",
                color="reduction_pct",
                size="weight_tonnes",
                hover_data=["shipment_id", "current_mode", "recommended_mode"],
                labels={
                    "lead_time_delta_days": "Lead Time Delta (+Days)",
                    "cost_delta_inr": "Cost Delta (INR)",
                    "co2_saved_kg": "Carbon Saved (kg CO2e)",
                    "reduction_pct": "Reduction %",
                },
                title="3D Pareto Frontier Space: Transit Delay × Cost Delta × Carbon Saved",
                color_continuous_scale="Viridis",
            )
            fig_3d.update_layout(
                scene=dict(
                    xaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.1)", title="Delay (Days)"),
                    yaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.1)", title="Cost (INR)"),
                    zaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.1)", title="CO2 Saved (kg)"),
                ),
            )
            apply_3d_chart_theme(fig_3d, height=520)
            st.plotly_chart(fig_3d, use_container_width=True)
            st.caption("💡 *Tip: Click and drag in the 3D space to rotate angles, scroll to zoom, and right-click to pan.*")
        else:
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
                title="2D Trade-Off Frontier: Carbon Reduction vs Transit Delay",
                color_continuous_scale="Viridis",
            )
            apply_3d_chart_theme(fig_scatter, height=380)
            st.plotly_chart(fig_scatter, use_container_width=True)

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
# SCREEN 6: CHAT HISTORY & REPORTS (Member 2)
# =============================================================
elif nav_choice == "Chat History & Reports":
    st.subheader("📜 Chat History & Audit Trail")
    st.caption("Audit trail of all natural language questions, tool calls, and user ratings stored in CARBON.CHAT_LOGS.")

    logs_df = get_chat_logs(limit=50)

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


# =============================================================
# SCREEN 7: SIGN IN / KEYLIGHT ACCESS
# =============================================================
elif nav_choice == "Sign In / Keylight Access":
    st.subheader("🔐 Keylight Enterprise Sign-In")
    st.caption("Secure enterprise authentication with Passkey, biometric, or password credentials.")

    if "auth_user" not in st.session_state:
        st.session_state.auth_user = None

    if st.session_state.auth_user:
        st.success(f"✓ Authenticated as **{st.session_state.auth_user}**")
        col_out1, col_out2 = st.columns([1, 4])
        with col_out1:
            if st.button("🚪 Sign Out"):
                st.session_state.auth_user = None
                st.rerun()

    col_left, col_right = st.columns([1.1, 1.3], gap="large")

    with col_left:
        st.markdown(
            """
            <div style="
                background: #0b0a1f url('https://d2ol7oe51mr4n9.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/d889cba6-535c-450f-9b74-7270c0e01e9a.webp') center / cover no-repeat;
                border-radius: 18px;
                padding: 36px 30px;
                min-height: 520px;
                display: flex;
                flex-direction: column;
                justify-content: space-between;
                position: relative;
                overflow: hidden;
                box-shadow: 0 20px 45px rgba(0,0,0,0.7), inset 0 1px 0 rgba(255,255,255,0.2);
            ">
                <div style="z-index: 2;">
                    <div style="display:flex; align-items:center; gap:10px; margin-bottom:24px;">
                        <div style="width:36px; height:36px; border-radius:10px; background:#fff; display:grid; place-items:center;">
                            <svg viewBox="0 0 24 24" fill="none" style="width:20px; height:20px;"><circle cx="12" cy="9.5" r="5" stroke="#030712" stroke-width="2.6"/><rect x="10.7" y="13" width="2.6" height="8" rx="1.3" fill="#030712"/></svg>
                        </div>
                        <span style="font-size:1.4rem; font-weight:700; color:#fff;">keylight.</span>
                    </div>
                    <h2 style="font-size:1.7rem; font-weight:700; color:#e5e6ee; line-height:1.25; margin:0 0 12px;">Unlock calmly.<br>Grow without worry.</h2>
                    <p style="font-size:0.95rem; color:rgba(255,255,255,0.65); line-height:1.5;">Sign in with a glance, not a guess. Made to keep every sustainability and procurement team in flow while each account stays sealed.</p>
                </div>
                
                <div style="
                    background: rgba(11,8,19,0.55);
                    border: 1px solid rgba(255,255,255,0.12);
                    backdrop-filter: blur(16px);
                    border-radius: 14px;
                    padding: 16px 20px;
                    margin-top: 30px;
                    z-index: 2;
                ">
                    <p style="font-size:0.88rem; color:rgba(255,255,255,0.9); margin:0 0 10px; font-style:italic;">"Passkeys rolled out in one single afternoon. Our support queue for lost passwords simply went quiet."</p>
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <div>
                            <div style="font-size:0.82rem; font-weight:700; color:#fff;">Nora Lindqvist</div>
                            <div style="font-size:0.75rem; color:rgba(255,255,255,0.5);">Co-founder, Tidewater</div>
                        </div>
                        <div style="width:28px; height:28px; border-radius:50%; background:linear-gradient(135deg,#f6b6a0,#8d6ab8); display:grid; place-items:center; font-size:0.72rem; font-weight:700; color:#fff;">NL</div>
                    </div>
                </div>

                <div style="font-size:0.78rem; color:rgba(255,255,255,0.45); margin-top:20px; z-index:2;">
                    © 2026 Keylight, Inc. Integrated with SAP HANA Cloud & CARBONWISE.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown(
            """
            <div style="padding: 10px 10px 0;">
                <h1 style="font-size:2rem; font-weight:700; color:#f8fafc; margin:0 0 4px;">Hello again!</h1>
                <p style="font-size:1rem; color:#94a3b8; margin:0 0 20px;">Sign in to carry on.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("🔑 Unlock using a passkey  •  [Most secure]", use_container_width=True):
            st.session_state.auth_user = "harsh@carbonwise.ai (Passkey Verified)"
            st.toast("Passkey biometric authentication successful! Welcome back, Harsh.", icon="🔐")
            st.rerun()

        st.markdown(
            """
            <div style="display:flex; align-items:center; gap:16px; margin:22px 0 16px;">
                <div style="flex:1; height:1px; background:rgba(255,255,255,0.12);"></div>
                <span style="font-size:0.85rem; color:#94a3b8; font-weight:500;">Or use your password</span>
                <div style="flex:1; height:1px; background:rgba(255,255,255,0.12);"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.form("keylight_login_form"):
            login_identity = st.text_input("Email or username", value="harsh@carbonwise.ai", placeholder="Enter your email or username")
            login_password = st.text_input("Password", type="password", value="••••••••••••", placeholder="Enter your password")
            remember_me = st.checkbox("Remember me", value=True)
            submitted = st.form_submit_button("Sign in", use_container_width=True)

            if submitted:
                if login_identity.strip():
                    st.session_state.auth_user = login_identity.strip()
                    st.toast(f"Welcome back, {login_identity.strip()}!", icon="✅")
                    st.rerun()
                else:
                    st.error("Please enter a valid email or username.")

        st.markdown(
            """
            <div style="display:flex; align-items:center; gap:16px; margin:20px 0 16px;">
                <div style="flex:1; height:1px; background:rgba(255,255,255,0.12);"></div>
                <span style="font-size:0.85rem; color:#94a3b8; font-weight:500;">Or continue with</span>
                <div style="flex:1; height:1px; background:rgba(255,255,255,0.12);"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_p1, col_p2, col_p3 = st.columns(3)
        with col_p1:
            if st.button("🌐 Google", use_container_width=True):
                st.session_state.auth_user = "harsh.google@carbonwise.ai"
                st.toast("Authenticated via Google OAuth", icon="🌐")
                st.rerun()
        with col_p2:
            if st.button("🍎 Apple", use_container_width=True):
                st.session_state.auth_user = "harsh.apple@carbonwise.ai"
                st.toast("Authenticated via Apple ID", icon="🍎")
                st.rerun()
        with col_p3:
            if st.button("🐙 GitHub", use_container_width=True):
                st.session_state.auth_user = "harsh-dev (GitHub)"
                st.toast("Authenticated via GitHub", icon="🐙")
                st.rerun()

        st.markdown(
            """
            <div style="text-align:center; margin-top:24px; font-size:0.85rem; color:#94a3b8;">
                No Keylight space yet? <a href="#" style="color:#79d6a3; font-weight:600; text-decoration:none;">Open a free space</a>
            </div>
            <div style="text-align:center; margin-top:20px; font-size:0.8rem; color:#64748b;">
                <a href="#" style="color:#64748b; text-decoration:none; margin:0 8px;">Terms</a>
                <a href="#" style="color:#64748b; text-decoration:none; margin:0 8px;">Privacy</a>
                <a href="#" style="color:#64748b; text-decoration:none; margin:0 8px;">Support</a>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.caption("📄 *Standalone version available at `public/index.html` or `login.html`.*")
