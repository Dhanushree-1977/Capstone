"""
Unified CARBONWISE Authentication Gate & Account Security UI for Streamlit.
Follows the CARBONWISE Login & Role-Based Access architecture:
  CARBONWISE -> LOGIN PAGE -> Enter Email & Password -> Validate Credentials
  -> Backend Authentication -> Is Valid? (NO: Show Error | YES: Identify Role)
  -> Role-Based Access (Manager | Planner | Admin) -> Dashboard
"""

from datetime import datetime, timedelta
import html
from typing import Any, Dict, List
import pandas as pd
import streamlit as st

from src.auth import (
    REGISTERABLE_ROLES,
    VALID_ROLES,
    admin_toggle_user_active,
    admin_unlock_user,
    admin_update_user_role,
    authenticate_password,
    authenticate_sso_or_passkey,
    change_password,
    confirm_password_reset,
    ensure_auth_tables,
    evaluate_password_strength,
    get_account_security_status,
    get_auth_audit_logs,
    get_login_telemetry,
    get_role_policy,
    get_user_activity_summary,
    get_user_profile,
    list_all_users,
    normalize_role,
    record_auth_event,
    register_user,
    request_mfa_challenge,
    request_password_reset,
    set_local_backup_password,
    set_mfa_enabled,
    update_user_profile,
    validate_credentials_input,
    verify_mfa_challenge,
)
from src.style_loader import inject_css_file

SESSION_DURATION_HOURS = {
    "8 Hours (Standard Shift)": 8,
    "1 Hour (High Security)": 1,
    "24 Hours (Extended)": 24,
}


def _html(block: str) -> str:
    """Flattens HTML indentation so Streamlit Markdown never renders indented divs as code blocks."""
    return "\n".join(line.lstrip() for line in block.splitlines() if line.strip())


def _format_human_time(iso_str: str) -> str:
    """Formats ISO timestamps cleanly for UI display."""
    if not iso_str or iso_str == "N/A":
        return "Current session"
    try:
        dt = datetime.fromisoformat(str(iso_str))
        return dt.strftime("%b %d, %Y • %H:%M")
    except ValueError:
        return str(iso_str)


def _avatar_initials(name: str) -> str:
    """Computes 1-2 character avatar initials from a full name."""
    parts = [p for p in (name or "U").strip().split() if p]
    if len(parts) >= 2:
        return (parts[0][0] + parts[-1][0]).upper()
    return parts[0][:2].upper() if parts else "CW"


def init_auth_session() -> None:
    """Initializes auth session state, enforces session timeout, and handles ?auth overrides."""
    ensure_auth_tables()

    defaults = {
        "authenticated": False,
        "auth_user": None,
        "auth_username": None,
        "auth_email": None,
        "auth_role": "Planner",
        "auth_method": None,
        "auth_login_at": None,
        "auth_expires_at": None,
        "user_role": "Planner",
        "auth_mode": "signin",
        "reset_email": "",
        "reset_code_hint": None,
        "mfa_pending_email": None,
        "mfa_code_hint": None,
        "mfa_session_hours": 8,
        "auth_flash_success": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    # Normalize any legacy role strings
    st.session_state.auth_role = normalize_role(st.session_state.get("auth_role"))
    st.session_state.user_role = normalize_role(st.session_state.get("user_role"))

    if st.session_state.authenticated and st.session_state.get("auth_expires_at"):
        try:
            exp_dt = datetime.fromisoformat(str(st.session_state.auth_expires_at))
            if datetime.now() > exp_dt:
                email = st.session_state.get("auth_email") or "unknown"
                record_auth_event(email, "SESSION_EXPIRED", "Session", "EXPIRED", "Session duration elapsed")
                st.session_state.authenticated = False
                st.session_state.auth_user = None
                st.session_state.auth_email = None
                st.session_state.auth_expires_at = None
        except ValueError:
            pass

    auth_param = str(st.query_params.get("auth", "")).strip().lower()
    if auth_param == "false":
        st.session_state.authenticated = False
        st.session_state.auth_user = None
        st.session_state.auth_email = None
        st.session_state.auth_method = None
        st.session_state.auth_login_at = None
        st.session_state.auth_expires_at = None
    elif auth_param == "true" and not st.session_state.authenticated:
        ok, user_meta, _ = authenticate_sso_or_passkey("passkey")
        if ok and user_meta:
            sign_in_user(user_meta, rerun=False)


def sign_in_user(user_meta: Dict[str, Any], rerun: bool = True, duration_hours: int = 8) -> None:
    """Commits authenticated user metadata and identified role into session state."""
    now = datetime.now()
    identified_role = normalize_role(user_meta.get("role"))
    st.session_state.authenticated = True
    st.session_state.auth_user = user_meta["full_name"]
    st.session_state.auth_username = user_meta.get("username")
    st.session_state.auth_email = user_meta["email"]
    st.session_state.auth_role = identified_role
    st.session_state.user_role = identified_role
    st.session_state.auth_method = user_meta.get("auth_method", "Email & Password")
    st.session_state.auth_login_at = user_meta.get("last_login_at", now.isoformat(timespec="seconds"))
    st.session_state.auth_expires_at = (now + timedelta(hours=int(duration_hours))).isoformat(timespec="seconds")
    st.session_state.auth_mode = "signin"
    st.session_state.reset_code_hint = None
    st.session_state.mfa_pending_email = None
    st.session_state.mfa_code_hint = None
    st.session_state.pop("main_nav_choice", None)
    st.session_state.auth_flash_success = None
    if rerun:
        st.rerun()


def sign_out_user() -> None:
    """Logs out the current user, records the audit event, and returns to the login gate."""
    user_email = st.session_state.get("auth_email") or str(st.session_state.get("auth_user") or "unknown")
    auth_method = st.session_state.get("auth_method") or "Session"
    record_auth_event(user_email, "LOGOUT", auth_method, "SUCCESS", "User signed out")

    st.session_state.authenticated = False
    st.session_state.auth_user = None
    st.session_state.auth_username = None
    st.session_state.auth_email = None
    st.session_state.auth_role = "Planner"
    st.session_state.user_role = "Planner"
    st.session_state.auth_method = None
    st.session_state.auth_login_at = None
    st.session_state.auth_expires_at = None
    st.session_state.auth_mode = "signin"
    st.session_state.reset_code_hint = None
    st.session_state.mfa_pending_email = None
    st.session_state.mfa_code_hint = None
    st.session_state.pop("main_nav_choice", None)

    if "auth" in st.query_params:
        del st.query_params["auth"]
    st.rerun()


def _inject_auth_gate_css() -> None:
    """Applies high-contrast CTA styling and hides empty sidebar on the login gate."""
    inject_css_file("styles/auth.css")
    inject_css_file("styles/auth_gate.css")


def _render_brand_panel() -> None:
    """Renders the CARBONWISE Authentication & Role-Based Access Architecture panel."""
    telemetry = get_login_telemetry()
    st.markdown(
        _html(
            f"""
            <div class="auth-brand-panel">
                <div>
                    <div class="auth-brand-header">
                        <div class="auth-brand-logo-row">
                            <div class="auth-logo-mark">CW</div>
                            <div>
                                <div class="auth-brand-title">CARBONWISE</div>
                                <div class="auth-brand-subtitle">ROLE-BASED ACCESS GATE</div>
                            </div>
                        </div>
                        <div class="auth-status-pill">
                            <span class="auth-live-dot"></span>ACTIVE
                        </div>
                    </div>

                    <div class="auth-brand-heading">
                        Authentication &amp; Access Flow
                    </div>
                    <p class="auth-brand-copy">
                        Credentials are validated in real time, authenticated against salted PBKDF2 hashes, and routed by role.
                    </p>

                    <div class="auth-flow-list">
                        <div class="auth-flow-step">
                            <strong>1. Enter Email &amp; Password</strong> → Input credentials
                        </div>
                        <div class="auth-flow-step">
                            <strong>2. Validate Credentials</strong> → Format &amp; required field checks
                        </div>
                        <div class="auth-flow-step auth-flow-step--cyan">
                            <strong>3. Backend Authentication</strong> → Is Valid? (NO: Show Error | YES: Identify Role)
                        </div>
                        <div class="auth-flow-step auth-flow-step--sky">
                            <strong>4. Role-Based Access</strong> → Route to Dashboard:
                            <div class="auth-role-chips">
                                <span class="auth-role-chip auth-role-chip--manager">Manager</span>
                                <span class="auth-role-chip auth-role-chip--planner">Planner</span>
                                <span class="auth-role-chip auth-role-chip--admin">Admin</span>
                            </div>
                        </div>
                    </div>

                    <div class="auth-telemetry-grid">
                        <div class="auth-telemetry-card">
                            <div class="auth-telemetry-label">Shipments Tracked</div>
                            <div class="auth-telemetry-value">{telemetry['shipments']:,}</div>
                        </div>
                        <div class="auth-telemetry-card">
                            <div class="auth-telemetry-label">Backend Engine</div>
                            <div class="auth-telemetry-value--engine">{telemetry['backend']}</div>
                        </div>
                    </div>
                </div>

                <div class="auth-brand-footer">
                    © 2026 CARBONWISE • Scope 3 Supply-Chain Carbon Analytics &amp; Role-Based Access Control
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def _render_password_strength_indicator(password: str, confirm_password: str = "") -> None:
    """Renders a visual strength bar and checklist for account creation / reset."""
    if not password:
        st.caption("Password policy: minimum 8 characters, at least 1 letter and 1 number or symbol.")
        return

    info = evaluate_password_strength(password)
    score = info["score"]
    label = info["label"]
    checks = info["checks"]
    tier = "weak" if score < 60 else ("medium" if score < 80 else "strong")

    match_ok = bool(confirm_password) and password == confirm_password
    items = [
        ("8+ chars", checks["min_length"]),
        ("Letters", checks["has_letter"]),
        ("Digit/Symbol", checks["has_number_or_symbol"]),
        ("Mixed Case", checks["has_mixed_case"]),
    ]
    if confirm_password:
        items.append(("Matches", match_ok))

    pills_html = "".join(
        f"<span class='pw-pill {'pw-pill--ok' if ok else 'pw-pill--pending'}'>"
        f"{'✓' if ok else '•'} {name}</span>"
        for name, ok in items
    )

    st.markdown(
        _html(
            f"""
            <div class="pw-strength">
                <div class="pw-strength__header">
                    <span class="pw-strength__label">Password Strength</span>
                    <strong class="pw-strength__score--{tier}">{label} ({score}%)</strong>
                </div>
                <div class="pw-strength__track">
                    <div class="pw-strength__fill pw-strength__fill--{tier} pw-strength__fill--{score}"></div>
                </div>
                <div class="pw-strength__pills">{pills_html}</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def _render_signin_panel() -> None:
    """
    Implements the exact Login flow:
      Enter Email & Password -> Validate Credentials -> Backend Authentication
      -> Is Valid? (NO: Show Error | YES: Identify Role -> Role-Based Dashboard)
    """
    st.markdown(
        _html(
            """
            <div class="auth-panel-header">
                <div class="auth-panel-title">Sign In to CARBONWISE</div>
                <div class="auth-panel-sub">Enter your email and password to access your role-based dashboard.</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    if st.session_state.get("auth_flash_success"):
        st.success(st.session_state.auth_flash_success)
        st.session_state.auth_flash_success = None

    # Optional Step 2: 2FA Challenge Screen if enabled on user's account
    if st.session_state.get("mfa_pending_email"):
        pending_email = st.session_state.mfa_pending_email
        st.info(
            f"**Two-Factor Verification Required** for `{pending_email}`.\n\n"
            f"Local Security Delivery Preview: 6-digit 2FA code is **`{st.session_state.get('mfa_code_hint')}`**."
        )
        with st.form("keylight_mfa_challenge_form"):
            mfa_code = st.text_input("6-digit 2FA verification code", placeholder="Enter 6-digit code")
            verify_btn = st.form_submit_button("Verify 2FA & Enter Dashboard →", use_container_width=True)
            if verify_btn:
                ok, user_meta, msg = verify_mfa_challenge(pending_email, mfa_code)
                if ok and user_meta:
                    st.toast(msg, icon="🔐")
                    sign_in_user(user_meta, duration_hours=int(st.session_state.get("mfa_session_hours", 8)))
                else:
                    st.error(msg)
        if st.button("← Cancel & return to Login", use_container_width=True, key="cancel_mfa_btn"):
            st.session_state.mfa_pending_email = None
            st.session_state.mfa_code_hint = None
            st.rerun()
        return

    with st.form("carbonwise_login_form"):
        email = st.text_input(
            "Email Address",
            placeholder="you@company.com",
            key="signin_email",
        )
        password = st.text_input(
            "Password",
            type="password",
            placeholder="Enter your password",
            key="signin_password",
        )
        session_label = st.selectbox("Session Lifetime", list(SESSION_DURATION_HOURS.keys()), index=0)
        submitted = st.form_submit_button("Sign In →", use_container_width=True)

        if submitted:
            # 1. Validate Credentials
            ok_valid, valid_err = validate_credentials_input(email, password)
            if not ok_valid:
                st.error(valid_err)
            else:
                # 2. Backend Authentication & Is Valid? check
                duration_hrs = SESSION_DURATION_HOURS.get(session_label, 8)
                ok_auth, user_meta, msg = authenticate_password(email, password)
                if not ok_auth or not user_meta:
                    # NO -> Show Error
                    st.error(msg)
                else:
                    # YES -> Identify Role -> Role-Based Access -> Dashboard
                    if user_meta.get("mfa_enabled"):
                        ok_c, code, _ = request_mfa_challenge(user_meta["email"])
                        if ok_c and code:
                            st.session_state.mfa_pending_email = user_meta["email"]
                            st.session_state.mfa_code_hint = code
                            st.session_state.mfa_session_hours = duration_hrs
                            st.rerun()
                    else:
                        st.toast(msg, icon="✅")
                        sign_in_user(user_meta, duration_hours=duration_hrs)

    st.markdown(
        _html(
            """
            <div class="auth-rbac-box">
                <strong class="auth-rbac-title">Role-Based Dashboards:</strong><br>
                • <strong class="auth-role-text--manager">Manager</strong> — Executive Carbon KPIs, Goals, Suppliers &amp; ESG Reports<br>
                • <strong class="auth-role-text--planner">Planner</strong> — Shipments, What-If Simulator, Forecasts &amp; Route Alternatives<br>
                • <strong class="auth-role-text--admin">Admin</strong> — Full Platform Access, MLOps Retraining &amp; User Directory
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def _render_register_panel() -> None:
    """Renders account registration with Manager / Planner / Admin role selection."""
    st.markdown(
        _html(
            """
            <div class="auth-panel-header">
                <div class="auth-panel-title">Create Workspace Account</div>
                <div class="auth-panel-sub">Register your email, password, and RBAC role (Manager, Planner, or Admin).</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    with st.form("keylight_register_form"):
        full_name = st.text_input("Full Name", placeholder="e.g. Aarav Sharma")
        email = st.text_input("Work Email", placeholder="you@company.com")
        role = st.selectbox("Select Role", REGISTERABLE_ROLES)
        pw1 = st.text_input(
            "Password (8+ chars, letters & digits/symbols)",
            type="password",
            placeholder="Create a strong password",
            key="reg_pw1",
        )
        pw2 = st.text_input(
            "Confirm Password",
            type="password",
            placeholder="Re-enter your password",
            key="reg_pw2",
        )
        _render_password_strength_indicator(pw1, pw2)
        reg_submit = st.form_submit_button("Create Account & Open Dashboard →", use_container_width=True)

        if reg_submit:
            if pw1 != pw2:
                st.error("Passwords do not match.")
            else:
                ok, user_meta, msg = register_user(full_name=full_name, email=email, password=pw1, role=role)
                if ok and user_meta:
                    st.toast(msg, icon="🎉")
                    sign_in_user(user_meta)
                else:
                    st.error(msg)


def _render_recover_panel() -> None:
    """Renders the two-step Password Recovery workflow."""
    st.markdown(
        _html(
            """
            <div class="auth-panel-header">
                <div class="auth-panel-title">Reset Password</div>
                <div class="auth-panel-sub">Request a 6-digit verification code and set a new password.</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    with st.form("keylight_recover_step1"):
        rec_email = st.text_input(
            "Registered Email",
            value=st.session_state.get("reset_email", ""),
            placeholder="you@company.com",
        )
        req_btn = st.form_submit_button("Send 6-Digit Recovery Code", use_container_width=True)
        if req_btn:
            ok, code, msg = request_password_reset(rec_email)
            if ok and code:
                st.session_state.reset_email = rec_email.strip().lower()
                st.session_state.reset_code_hint = code
                st.success(msg)
            else:
                st.error(msg)

    if st.session_state.get("reset_code_hint"):
        st.info(
            f"**Local Security Delivery Preview:** Verification code for "
            f"`{st.session_state.reset_email}` is **`{st.session_state.reset_code_hint}`** (valid 10 minutes)."
        )

    with st.form("keylight_recover_step2"):
        confirm_email = st.text_input(
            "Email",
            value=st.session_state.get("reset_email", ""),
            placeholder="Registered email",
            key="rec_confirm_email",
        )
        code_input = st.text_input("6-digit verification code", placeholder="Enter 6-digit code")
        new_pw = st.text_input("New password", type="password", placeholder="8+ chars, letters & numbers/symbols")
        confirm_pw = st.text_input("Confirm new password", type="password", placeholder="Re-enter new password")
        reset_btn = st.form_submit_button("Reset Password & Unlock Account →", use_container_width=True)

        if reset_btn:
            if new_pw != confirm_pw:
                st.error("New passwords do not match.")
            else:
                ok, msg = confirm_password_reset(confirm_email, code_input, new_pw)
                if ok:
                    st.session_state.reset_code_hint = None
                    st.session_state.auth_flash_success = msg
                    st.session_state.auth_mode = "signin"
                    st.rerun()
                else:
                    st.error(msg)


def render_auth_gate() -> None:
    """Renders the CARBONWISE Login Page and blocks unauthenticated access."""
    _inject_auth_gate_css()

    st.markdown(
        _html(
            """
            <div class="auth-gate-hero">
                <span class="pill-3d">🔐 CARBONWISE Security Gate</span>
                <div class="auth-gate-title">
                    CARBONWISE
                </div>
                <div class="auth-gate-sub">
                    Role-Based Supply-Chain Carbon Analytics — Manager, Planner &amp; Admin Portals
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    col_brand, col_form = st.columns([1.05, 1.25], gap="large")
    with col_brand:
        _render_brand_panel()

    with col_form:
        m1, m2, m3 = st.columns(3)
        mode = st.session_state.get("auth_mode", "signin")
        with m1:
            if st.button("🔑 Login", use_container_width=True, type="primary" if mode == "signin" else "secondary", key="mode_signin"):
                st.session_state.auth_mode = "signin"
                st.rerun()
        with m2:
            if st.button("✨ Register", use_container_width=True, type="primary" if mode == "register" else "secondary", key="mode_register"):
                st.session_state.auth_mode = "register"
                st.rerun()
        with m3:
            if st.button("🛡️ Reset Password", use_container_width=True, type="primary" if mode == "recover" else "secondary", key="mode_recover"):
                st.session_state.auth_mode = "recover"
                st.rerun()

        if mode == "register":
            _render_register_panel()
        elif mode == "recover":
            _render_recover_panel()
        else:
            _render_signin_panel()

    st.stop()


def _render_hero_identity_card(
    user_name: str,
    user_email: str,
    assigned_role: str,
    active_role: str,
    auth_method: str,
    login_at: str,
    expires_at: str,
) -> None:
    """Renders a non-truncating glassmorphic Hero Identity Card."""
    initials = _avatar_initials(user_name)
    formatted_time = _format_human_time(login_at)
    formatted_exp = _format_human_time(expires_at) if expires_at else "Session active"
    policy = get_role_policy(active_role)
    persona_note = (
        f"Previewing <strong>{policy['dashboard_title']}</strong> (Assigned: {assigned_role})"
        if active_role != assigned_role
        else f"Routed to <strong>{policy['dashboard_title']}</strong>"
    )

    col_card, col_action = st.columns([4.6, 1.1], gap="medium")
    with col_card:
        st.markdown(
            _html(
                f"""
                <div class="auth-identity-card">
                    <div class="auth-identity-left">
                        <div class="auth-identity-avatar">{initials}</div>
                        <div>
                            <div class="auth-identity-name">{user_name}</div>
                            <div class="auth-identity-meta">
                                <code>{user_email}</code> &nbsp;•&nbsp; Signed in {formatted_time} &nbsp;•&nbsp; Expires {formatted_exp}
                            </div>
                            <div class="auth-identity-persona">{persona_note}</div>
                        </div>
                    </div>
                    <div class="auth-identity-badges">
                        <span class="auth-badge-role">🛡️ Role: {assigned_role}</span>
                        <span class="auth-badge-method">🔐 {auth_method}</span>
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
    with col_action:
        st.markdown("<div class='auth-action-spacer'></div>", unsafe_allow_html=True)
        if st.button("🚪 Sign Out", use_container_width=True, key="account_signout_btn"):
            sign_out_user()


def _render_profile_and_credentials_tab(user_name: str, user_email: str, auth_method: str) -> None:
    """Balanced 2-column tab for profile editing, password rotation, 2FA, and account health."""
    sec = get_account_security_status(user_email)
    col_left, col_right = st.columns([1.25, 1.0], gap="large")

    with col_left:
        st.markdown("#### 👤 Profile Details")
        with st.form("profile_update_form"):
            new_name = st.text_input("Display Name", value=user_name)
            if st.form_submit_button("Save Display Name"):
                ok, msg = update_user_profile(user_email, new_name)
                if ok:
                    st.session_state.auth_user = new_name.strip()
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

        st.markdown("#### 🔑 Password & Credentials")
        is_local = sec.get("auth_provider") == "local"
        if not is_local:
            st.caption(f"Signed in via **{auth_method}**. Configure a local password below if needed.")
            with st.form("backup_pw_form"):
                new_pw = st.text_input("New password (8+ chars, letters & digits/symbols)", type="password")
                conf_pw = st.text_input("Confirm password", type="password")
                if st.form_submit_button("Save Password"):
                    if new_pw != conf_pw:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg = set_local_backup_password(user_email, new_pw)
                        if ok:
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)
        else:
            with st.form("account_change_pw_form"):
                cur_pw = st.text_input("Current password", type="password")
                new_pw = st.text_input("New password (8+ chars, letters & digits/symbols)", type="password")
                conf_pw = st.text_input("Confirm new password", type="password")
                if st.form_submit_button("Update Password"):
                    if new_pw != conf_pw:
                        st.error("New passwords do not match.")
                    else:
                        ok, msg = change_password(user_email, cur_pw, new_pw)
                        if ok:
                            st.success(msg)
                        else:
                            st.error(msg)

    with col_right:
        lock_badge = "🔒 Temporarily Locked" if sec["is_locked"] else "✅ Active & Unlocked"
        attempts = sec["failed_attempts"]
        max_att = sec["max_attempts"]
        last_login_fmt = _format_human_time(sec["last_login_at"])
        created_fmt = _format_human_time(sec["created_at"])
        mfa_on = sec.get("mfa_enabled", False)

        mfa_status_cls = "auth-security-val--ok" if mfa_on else "auth-security-val--warn"
        st.markdown(
            _html(
                f"""
                <div class="auth-security-card">
                    <div class="auth-security-card__title">
                        🛡️ Security Policy &amp; Account Health
                    </div>
                    <div class="auth-security-list">
                        <div class="auth-security-row">
                            <span>Account Status</span>
                            <strong class="auth-security-val--ok">{lock_badge}</strong>
                        </div>
                        <div class="auth-security-row">
                            <span>Two-Factor Auth (2FA)</span>
                            <strong class="{mfa_status_cls}">{'🟢 Enabled' if mfa_on else '⚪ Optional (Off)'}</strong>
                        </div>
                        <div class="auth-security-row">
                            <span>Failed Login Attempts</span>
                            <strong>{attempts} / {max_att}</strong>
                        </div>
                        <div class="auth-security-row">
                            <span>Account Created</span>
                            <span>{created_fmt}</span>
                        </div>
                        <div class="auth-security-row">
                            <span>Last Verified Login</span>
                            <span>{last_login_fmt}</span>
                        </div>
                    </div>
                    <hr class="auth-security-hr">
                    <div class="auth-policy-title">Password Policy</div>
                    <ul class="auth-policy-list">
                        <li>Minimum 8 characters with letters and digits/symbols</li>
                        <li>PBKDF2-HMAC-SHA256 (120,000 iterations + 16-byte salt)</li>
                        <li>Automatic 5-minute lockout after 5 consecutive failures</li>
                    </ul>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        mfa_btn_label = "Disable 2FA Challenge" if mfa_on else "Enable 2FA Challenge on Login"
        if st.button(f"🔐 {mfa_btn_label}", use_container_width=True, key="toggle_mfa_btn"):
            ok, msg = set_mfa_enabled(user_email, not mfa_on)
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)


def _render_rbac_matrix_tab(assigned_role: str, active_role: str) -> None:
    """Renders the RBAC role capabilities matrix for Manager, Planner, and Admin."""
    st.markdown(
        f"Identified Role: **{assigned_role}** (Active Dashboard: **{active_role}**)."
    )
    matrix_rows: List[Dict[str, str]] = [
        {
            "Screen / Capability": "Home Dashboard",
            "Manager": "✅ Manager Dashboard",
            "Planner": "✅ Planner Dashboard",
            "Admin": "✅ Admin Dashboard",
        },
        {
            "Screen / Capability": "Shipment Management & What-If Simulator",
            "Manager": "🔒 Planner Scope",
            "Planner": "✅ Full Operational Access",
            "Admin": "✅ Full Access",
        },
        {
            "Screen / Capability": "ML Predictions & Alternative Recommendations",
            "Manager": "🔒 Planner Scope",
            "Planner": "✅ Forecasts & Route Trade-Offs",
            "Admin": "✅ Full Access",
        },
        {
            "Screen / Capability": "Supplier Intelligence, Goals & Actions",
            "Manager": "✅ Full Oversight & Target Tracking",
            "Planner": "🔒 Manager Scope",
            "Admin": "✅ Full Access",
        },
        {
            "Screen / Capability": "ESG Reports, Data Health & MLOps",
            "Manager": "✅ ESG Reports & Audit Export",
            "Planner": "🔒 Manager/Admin Scope",
            "Admin": "✅ Full MLOps Retraining & Registry",
        },
        {
            "Screen / Capability": "AI Anomaly Center & AI Assistant",
            "Manager": "✅ Full Access",
            "Planner": "✅ Full Access",
            "Admin": "✅ Full Access",
        },
        {
            "Screen / Capability": "User Directory & Role Management",
            "Manager": "❌ Admin Only",
            "Planner": "❌ Admin Only",
            "Admin": "✅ Manage Users, Roles & Unlocks",
        },
    ]
    st.dataframe(pd.DataFrame(matrix_rows), use_container_width=True, hide_index=True)


def _render_audit_log_tab() -> None:
    """Renders filterable, searchable, exportable Authentication Audit Log."""
    all_logs = get_auth_audit_logs(limit=200)
    total_events = len(all_logs)
    success_cnt = sum(
        1 for l in all_logs
        if str(l.get("STATUS", "")).upper() == "SUCCESS"
        and "LOGIN" in str(l.get("EVENT_TYPE", "")).upper()
    )
    denied_cnt = sum(1 for l in all_logs if str(l.get("STATUS", "")).upper() in ("DENIED", "LOCKED"))
    logout_cnt = sum(1 for l in all_logs if str(l.get("EVENT_TYPE", "")).upper() == "LOGOUT")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Audit Events", total_events)
    m2.metric("Successful Logins", success_cnt)
    m3.metric("Denied / Locked", denied_cnt)
    m4.metric("Sign-Outs", logout_cnt)

    f1, f2, f3 = st.columns([1.2, 1.8, 1.0])
    with f1:
        status_filter = st.selectbox("Filter Status:", ["All", "SUCCESS", "DENIED", "LOCKED", "ISSUED", "EXPIRED"], key="audit_status_filter")
    with f2:
        email_search = st.text_input("Search by Email:", placeholder="Filter audit events by email...", key="audit_email_search")
    with f3:
        limit_rows = st.selectbox("Max Rows:", [25, 50, 100, 200], index=1, key="audit_limit_select")

    filtered = get_auth_audit_logs(limit=int(limit_rows), status_filter=status_filter, search_email=email_search)
    if filtered:
        df_logs = pd.DataFrame(filtered)
        status_badges = {
            "SUCCESS": "🟢 SUCCESS",
            "DENIED": "🔴 DENIED",
            "LOCKED": "🟠 LOCKED",
            "ISSUED": "🔵 ISSUED",
            "EXPIRED": "🟡 EXPIRED",
        }
        df_logs["STATUS"] = df_logs["STATUS"].map(lambda s: status_badges.get(str(s).upper(), str(s)))
        st.dataframe(df_logs, use_container_width=True, hide_index=True)

        csv_data = pd.DataFrame(filtered).to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Export Audit Log (CSV)",
            data=csv_data,
            file_name="carbonwise_auth_audit_log.csv",
            mime="text/csv",
        )
    else:
        st.caption("No matching authentication events found.")


def _render_admin_user_directory_tab(admin_email: str) -> None:
    """Admin-only user management tab for viewing roles, unlocking, and toggling user status."""
    users = list_all_users()
    if not users:
        st.info("No registered users found yet.")
        return

    df_users = pd.DataFrame(users)
    cols = ["USER_ID", "FULL_NAME", "EMAIL", "USERNAME", "ROLE", "IS_ACTIVE", "FAILED_ATTEMPTS", "LAST_LOGIN_AT"]
    if "MFA_ENABLED" in df_users.columns:
        cols.insert(5, "MFA_ENABLED")
    df_display = df_users[cols].copy()
    df_display["IS_ACTIVE"] = df_display["IS_ACTIVE"].map(lambda v: "🟢 Active" if int(v or 0) == 1 else "🔴 Disabled")
    if "MFA_ENABLED" in df_display.columns:
        df_display["MFA_ENABLED"] = df_display["MFA_ENABLED"].map(lambda v: "🔐 On" if int(v or 0) == 1 else "Off")
    st.dataframe(df_display, use_container_width=True, hide_index=True)

    st.markdown("##### ⚙️ Manage User Access")
    target_emails = [u["EMAIL"] for u in users]
    selected_email = st.selectbox("Select User Account:", target_emails, key="admin_target_email")
    selected_row = next(u for u in users if u["EMAIL"] == selected_email)

    c1, c2, c3 = st.columns([1.6, 1.0, 1.0])
    with c1:
        new_role = st.selectbox(
            "Assign Role:",
            VALID_ROLES,
            index=VALID_ROLES.index(selected_row["ROLE"]) if selected_row["ROLE"] in VALID_ROLES else 0,
            key="admin_role_select",
        )
        if st.button("Update Role", use_container_width=True, key="admin_update_role_btn"):
            ok, msg = admin_update_user_role(admin_email, selected_email, new_role)
            if ok:
                if selected_email.lower() == (admin_email or "").lower():
                    st.session_state.auth_role = new_role
                    st.session_state.user_role = new_role
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

    with c2:
        st.markdown("<div class='auth-section-spacer'></div>", unsafe_allow_html=True)
        if st.button("🔓 Unlock Account", use_container_width=True, key="admin_unlock_btn"):
            ok, msg = admin_unlock_user(admin_email, selected_email)
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

    with c3:
        st.markdown("<div class='auth-section-spacer'></div>", unsafe_allow_html=True)
        currently_active = int(selected_row.get("IS_ACTIVE", 1)) == 1
        btn_label = "🚫 Deactivate" if currently_active else "✅ Reactivate"
        if st.button(btn_label, use_container_width=True, key="admin_toggle_active_btn"):
            ok, msg = admin_toggle_user_active(admin_email, selected_email, not currently_active)
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)


def _set_nav_target(screen_name: str) -> None:
    """Updates main navigation selection safely inside a widget callback before rerun."""
    st.session_state.main_nav_choice = screen_name


def render_sidebar_profile_card() -> None:
    """Renders a compact user profile segment in the sidebar with quick Profile & Sign Out actions."""
    inject_css_file("styles/auth.css")
    user_name = st.session_state.get("auth_user") or "Authenticated User"
    user_email = st.session_state.get("auth_email") or ""
    username = st.session_state.get("auth_username") or (user_email.split("@")[0] if "@" in user_email else "user")
    assigned_role = normalize_role(st.session_state.get("auth_role"))
    auth_method = st.session_state.get("auth_method") or "Session"
    initials = _avatar_initials(user_name)

    st.sidebar.markdown(
        _html(
            f"""
            <div class="sidebar-profile-card">
                <div class="sidebar-profile-row">
                    <div class="sidebar-profile-avatar">{html.escape(initials)}</div>
                    <div class="sidebar-profile-info">
                        <div class="sidebar-profile-name">{html.escape(user_name)}</div>
                        <div class="sidebar-profile-handle">@{html.escape(username)} • {html.escape(user_email)}</div>
                    </div>
                </div>
                <div class="sidebar-profile-badges">
                    <span class="sidebar-profile-pill sidebar-profile-pill--role">🛡️ {html.escape(assigned_role)}</span>
                    <span class="sidebar-profile-pill sidebar-profile-pill--method">🔐 {html.escape(auth_method)}</span>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    col_p1, col_p2 = st.sidebar.columns(2)
    with col_p1:
        st.button(
            "👤 Profile",
            use_container_width=True,
            key="sidebar_open_profile_btn",
            on_click=_set_nav_target,
            args=("My Profile",),
        )
    with col_p2:
        if st.button("🚪 Sign Out", use_container_width=True, key="sidebar_signout_btn"):
            sign_out_user()


def render_profile_screen() -> None:
    """Renders the dedicated My Profile workspace for viewing and updating user & organization details."""
    inject_css_file("styles/auth.css")
    st.subheader("👤 My Profile")
    st.caption("Manage your CARBONWISE identity, workspace details, role permissions, and recent account activity.")

    user_email = st.session_state.get("auth_email") or ""
    profile = get_user_profile(user_email)
    user_name = profile.get("full_name") or st.session_state.get("auth_user") or "Authenticated User"
    username = profile.get("username") or st.session_state.get("auth_username") or "user"
    assigned_role = normalize_role(profile.get("role") or st.session_state.get("auth_role"))
    active_role = normalize_role(st.session_state.get("user_role") or assigned_role)
    auth_method = st.session_state.get("auth_method") or "Email & Password"
    login_at = _format_human_time(st.session_state.get("auth_login_at") or profile.get("last_login_at") or "")
    created_at = _format_human_time(profile.get("created_at") or "")
    policy = get_role_policy(active_role)
    activity = get_user_activity_summary(user_email, limit=6)

    initials = _avatar_initials(user_name)
    job_parts = [p for p in [profile.get("job_title"), profile.get("department"), profile.get("organization")] if p]
    headline = " • ".join(job_parts) if job_parts else f"{assigned_role} Workspace Member"
    location_str = f" • 📍 {profile['location']}" if profile.get("location") else ""
    bio_block = (
        f'<div class="profile-bio-quote">{html.escape(profile["bio"])}</div>'
        if profile.get("bio")
        else ""
    )

    st.markdown(
        _html(
            f"""
            <div class="profile-hero-card">
                <div class="profile-hero-main">
                    <div class="profile-hero-left">
                        <div class="profile-avatar-lg">{html.escape(initials)}</div>
                        <div>
                            <div class="profile-hero-name">{html.escape(user_name)}</div>
                            <div class="profile-hero-title">{html.escape(headline)}</div>
                            <div class="profile-hero-meta">
                                @{html.escape(username)} &nbsp;•&nbsp; <code>{html.escape(user_email or 'N/A')}</code>{html.escape(location_str)}
                            </div>
                        </div>
                    </div>
                    <div class="auth-identity-badges">
                        <span class="auth-badge-role">🛡️ {html.escape(assigned_role)}</span>
                        <span class="auth-badge-method">🔐 {html.escape(auth_method)}</span>
                    </div>
                </div>
                {bio_block}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    mfa_label = "Enabled" if profile.get("mfa_enabled") else "Optional (Off)"
    st.markdown(
        _html(
            f"""
            <div class="profile-stat-grid">
                <div class="profile-stat-card">
                    <div class="profile-stat-label">Assigned Role</div>
                    <div class="profile-stat-value">{html.escape(assigned_role)}</div>
                    <div class="profile-stat-sub">{html.escape(policy['dashboard_title'])}</div>
                </div>
                <div class="profile-stat-card">
                    <div class="profile-stat-label">2FA Protection</div>
                    <div class="profile-stat-value">{html.escape(mfa_label)}</div>
                    <div class="profile-stat-sub">PBKDF2-SHA256 Identity</div>
                </div>
                <div class="profile-stat-card">
                    <div class="profile-stat-label">Verified Sign-Ins</div>
                    <div class="profile-stat-value">{activity['successful_logins']}</div>
                    <div class="profile-stat-sub">Last: {html.escape(login_at)}</div>
                </div>
                <div class="profile-stat-card">
                    <div class="profile-stat-label">Member Since</div>
                    <div class="profile-stat-value">{html.escape(created_at)}</div>
                    <div class="profile-stat-sub">{activity['total_events']} audit events</div>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    col_form, col_side = st.columns([1.35, 1.0], gap="large")

    with col_form:
        st.markdown("#### ✏️ Personal & Workspace Information")
        with st.form("profile_details_form"):
            f1, f2 = st.columns(2)
            with f1:
                new_full_name = st.text_input("Full Name", value=user_name, key="prof_full_name")
                new_job_title = st.text_input(
                    "Job Title",
                    value=profile.get("job_title", ""),
                    placeholder="e.g. Supply Chain Sustainability Lead",
                    key="prof_job_title",
                )
                new_organization = st.text_input(
                    "Organization",
                    value=profile.get("organization", ""),
                    placeholder="e.g. CARBONWISE Global Logistics",
                    key="prof_organization",
                )
                new_phone = st.text_input(
                    "Work Phone",
                    value=profile.get("phone", ""),
                    placeholder="e.g. +91 98765 43210",
                    key="prof_phone",
                )
            with f2:
                new_username = st.text_input("Username", value=username, key="prof_username")
                new_department = st.text_input(
                    "Department",
                    value=profile.get("department", ""),
                    placeholder="e.g. Scope 3 & ESG Operations",
                    key="prof_department",
                )
                new_location = st.text_input(
                    "Location",
                    value=profile.get("location", ""),
                    placeholder="e.g. Bengaluru, India",
                    key="prof_location",
                )
                st.text_input("Email Address (Primary ID)", value=user_email, disabled=True, key="prof_email_readonly")

            new_bio = st.text_area(
                "Role Focus & Sustainability Bio",
                value=profile.get("bio", ""),
                placeholder="Describe your supply-chain decarbonization focus, KPIs, or corridor responsibilities...",
                height=90,
                key="prof_bio",
            )

            save_profile = st.form_submit_button("💾 Save Profile Changes", use_container_width=True)
            if save_profile:
                ok, msg = update_user_profile(
                    email=user_email,
                    full_name=new_full_name,
                    username=new_username,
                    job_title=new_job_title,
                    department=new_department,
                    organization=new_organization,
                    location=new_location,
                    phone=new_phone,
                    bio=new_bio,
                )
                if ok:
                    updated = get_user_profile(user_email)
                    st.session_state.auth_user = updated.get("full_name") or new_full_name.strip()
                    st.session_state.auth_username = updated.get("username") or new_username.strip().lower()
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    with col_side:
        allowed_screens = policy.get("allowed_screens")
        if allowed_screens is None:
            scope_items = ["All 14 Platform Screens", "MLOps Retraining", "Admin User Directory"]
        else:
            scope_items = list(allowed_screens)
        scope_chips_html = "".join(
            f'<span class="profile-scope-chip">{html.escape(item)}</span>'
            for item in scope_items
        )
        st.markdown(
            _html(
                f"""
                <div class="profile-scope-card">
                    <div class="profile-scope-title">🛡️ Role Scope: {html.escape(active_role)}</div>
                    <div class="profile-scope-desc">{html.escape(policy['summary'])}</div>
                    <div class="profile-scope-list">{scope_chips_html}</div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        recent_events = activity.get("recent_events", [])
        if recent_events:
            events_html = "".join(
                f"""
                <div class="profile-activity-item">
                    <div class="profile-activity-event">{html.escape(str(ev.get('EVENT_TYPE', 'EVENT')))} • {html.escape(str(ev.get('STATUS', '')))}</div>
                    <div class="profile-activity-meta">{html.escape(_format_human_time(str(ev.get('CREATED_AT', ''))))} — {html.escape(str(ev.get('DETAILS', '')))}</div>
                </div>
                """
                for ev in recent_events
            )
        else:
            events_html = '<div class="profile-activity-meta">No recent account activity recorded yet.</div>'

        st.markdown(
            _html(
                f"""
                <div class="profile-activity-card">
                    <div class="profile-scope-title">🕒 Recent Account Activity</div>
                    {events_html}
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        st.button(
            "🔐 Open Security, Password & 2FA Settings →",
            use_container_width=True,
            key="profile_to_security_btn",
            on_click=_set_nav_target,
            args=("Account & Security",),
        )


def render_account_security_screen() -> None:
    """Renders the Account & Security Console for signed-in Manager, Planner, or Admin users."""
    inject_css_file("styles/auth.css")
    st.subheader("🔐 CARBONWISE Account & Role-Based Security")
    st.caption("Manage your profile, security credentials, 2FA, RBAC permissions, and authentication audit trail.")

    user_name = st.session_state.get("auth_user") or "Authenticated User"
    user_email = st.session_state.get("auth_email") or "N/A"
    assigned_role = normalize_role(st.session_state.get("auth_role"))
    active_role = normalize_role(st.session_state.get("user_role") or assigned_role)
    auth_method = st.session_state.get("auth_method") or "Email & Password"
    login_at = st.session_state.get("auth_login_at") or "Current session"
    expires_at = st.session_state.get("auth_expires_at") or ""

    _render_hero_identity_card(
        user_name=user_name,
        user_email=user_email,
        assigned_role=assigned_role,
        active_role=active_role,
        auth_method=auth_method,
        login_at=login_at,
        expires_at=expires_at,
    )

    st.markdown("---")

    if assigned_role == "Admin":
        tab_prof, tab_rbac, tab_audit, tab_admin = st.tabs(
            [
                "👤 Profile & Credentials",
                "🛡️ Role-Based Access",
                "📜 Authentication Audit Log",
                "👥 User Directory",
            ]
        )
        with tab_prof:
            _render_profile_and_credentials_tab(user_name, user_email, auth_method)
        with tab_rbac:
            _render_rbac_matrix_tab(assigned_role, active_role)
        with tab_audit:
            _render_audit_log_tab()
        with tab_admin:
            _render_admin_user_directory_tab(user_email)
    else:
        tab_prof, tab_rbac, tab_audit = st.tabs(
            [
                "👤 Profile & Credentials",
                "🛡️ Role-Based Access",
                "📜 Authentication Audit Log",
            ]
        )
        with tab_prof:
            _render_profile_and_credentials_tab(user_name, user_email, auth_method)
        with tab_rbac:
            _render_rbac_matrix_tab(assigned_role, active_role)
        with tab_audit:
            _render_audit_log_tab()
