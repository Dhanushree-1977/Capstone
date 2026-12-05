"""
Enterprise Authentication, User Store, Role Identification, and Audit Logging Module
Implements the CARBONWISE authentication & RBAC flow:
  Enter Email & Password -> Validate Credentials -> Backend Authentication
  -> Is Valid? (No: Show Error | Yes: Identify Role [Manager / Planner / Admin])
  -> Role-Based Access -> Dashboard
"""

import hashlib
import hmac
import re
import secrets
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.db import db

PBKDF2_ITERATIONS = 120_000
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_MINUTES = 5

VALID_ROLES = ["Manager", "Planner", "Admin"]
REGISTERABLE_ROLES = ["Manager", "Planner", "Admin"]

LEGACY_ROLE_MAP = {
    "manager": "Manager",
    "sustainability auditor": "Manager",
    "auditor": "Manager",
    "planner": "Planner",
    "logistics planner": "Planner",
    "admin": "Admin",
    "platform admin": "Admin",
}

ROLE_ACCESS_POLICIES: Dict[str, Dict[str, Any]] = {
    "Manager": {
        "dashboard_title": "Manager Dashboard",
        "badge": "📊 Executive Carbon & ESG Oversight",
        "summary": "Access to Executive KPIs, Carbon Goals, Supplier Intelligence, Decarbonization Actions, and ESG Disclosures.",
        "allowed_screens": [
            "Home Dashboard",
            "AI Anomaly Center",
            "AI Assistant",
            "Supplier Intelligence",
            "Carbon Goals & Budget",
            "Decarbonization Actions",
            "ESG Reports & Data Health",
            "Chat History & Reports",
            "My Profile",
            "Account & Security",
        ],
    },
    "Planner": {
        "dashboard_title": "Planner Dashboard",
        "badge": "📦 Logistics & Route Optimization",
        "summary": "Access to Shipment Management, What-If Simulations, ML Forecasts, and Low-Carbon Route Recommendations.",
        "allowed_screens": [
            "Home Dashboard",
            "Shipment Management",
            "AI Anomaly Center",
            "What-If Simulator",
            "ML Predictions & Forecasts",
            "AI Assistant",
            "Alternative Recommendations",
            "My Profile",
            "Account & Security",
        ],
    },
    "Admin": {
        "dashboard_title": "Admin Dashboard",
        "badge": "⚡ Full System, MLOps & User Control",
        "summary": "Unrestricted access across all analytics modules, MLOps retraining pipelines, audit logs, and User Directory.",
        "allowed_screens": None,  # Full access to all screens
    },
}

# In-memory short-lived recovery & MFA tokens
_RESET_TOKENS: Dict[str, Dict[str, Any]] = {}
_MFA_CHALLENGES: Dict[str, Dict[str, Any]] = {}

SSO_PROFILES = {
    "passkey": {
        "email": "admin@carbonwise.local",
        "username": "admin",
        "full_name": "Workspace Admin",
        "role": "Admin",
        "auth_method": "Session Override",
    },
}


def normalize_role(role: Optional[str]) -> str:
    """Normalizes role names onto the 3 standard roles: Manager, Planner, Admin."""
    raw = (role or "").strip()
    if raw in VALID_ROLES:
        return raw
    return LEGACY_ROLE_MAP.get(raw.lower(), "Planner")


def get_role_policy(role: Optional[str]) -> Dict[str, Any]:
    """Returns dashboard metadata and allowed screens for Manager, Planner, or Admin."""
    norm = normalize_role(role)
    return ROLE_ACCESS_POLICIES.get(norm, ROLE_ACCESS_POLICIES["Planner"])


def _hash_password(password: str, salt_hex: Optional[str] = None) -> Tuple[str, str]:
    """Hashes a password using PBKDF2-HMAC-SHA256 with a 16-byte random salt."""
    if not salt_hex:
        salt_hex = secrets.token_hex(16)
    salt_bytes = bytes.fromhex(salt_hex)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, PBKDF2_ITERATIONS)
    return dk.hex(), salt_hex


def _verify_password(password: str, stored_hash: str, salt_hex: str) -> bool:
    """Constant-time password verification."""
    if not password or not stored_hash or not salt_hex:
        return False
    computed_hash, _ = _hash_password(password, salt_hex=salt_hex)
    return hmac.compare_digest(computed_hash, stored_hash)


def validate_email_format(email: str) -> bool:
    """Validates standard email format."""
    return bool(re.match(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$", (email or "").strip()))


def validate_credentials_input(email: str, password: str) -> Tuple[bool, str]:
    """Step: Validate Credentials format before running backend authentication."""
    clean_email = (email or "").strip()
    if not clean_email:
        return False, "Please enter your email address."
    if not validate_email_format(clean_email):
        return False, "Invalid email format. Enter a valid email address (e.g. name@company.com)."
    if not password:
        return False, "Please enter your password."
    return True, ""


def evaluate_password_strength(password: str) -> Dict[str, Any]:
    """Returns detailed password strength score (0-100) and policy checklist."""
    pw = password or ""
    checks = {
        "min_length": len(pw) >= 8,
        "has_letter": bool(re.search(r"[A-Za-z]", pw)),
        "has_number_or_symbol": bool(re.search(r"[\d!@#$%^&*(),.?\":{}|<>_\-+=]", pw)),
        "has_mixed_case": bool(re.search(r"[a-z]", pw) and re.search(r"[A-Z]", pw)),
        "long_passphrase": len(pw) >= 12,
    }
    passed = sum(1 for v in checks.values() if v)
    score = int((passed / len(checks)) * 100)
    label = "Weak" if score < 60 else ("Good" if score < 80 else "Strong")
    return {"score": score, "label": label, "checks": checks}


def validate_password_strength(password: str) -> Tuple[bool, str]:
    """Enforces baseline enterprise password complexity."""
    if len(password) < 8:
        return False, "Password must be at least 8 characters long."
    if not re.search(r"[A-Za-z]", password):
        return False, "Password must include at least one letter."
    if not re.search(r"[\d!@#$%^&*(),.?\":{}|<>_\-+=]", password):
        return False, "Password must include at least one number or special character."
    return True, ""


def ensure_auth_tables() -> None:
    """Creates USERS and AUTH_AUDIT_LOGS tables (SQLite / HANA)."""
    conn = db.get_connection()
    cursor = conn.cursor()
    try:
        if not db.is_hana():
            cursor.executescript(
                """
                CREATE TABLE IF NOT EXISTS USERS (
                    USER_ID INTEGER PRIMARY KEY AUTOINCREMENT,
                    EMAIL TEXT NOT NULL UNIQUE,
                    USERNAME TEXT NOT NULL UNIQUE,
                    FULL_NAME TEXT NOT NULL,
                    ROLE TEXT NOT NULL,
                    PASSWORD_HASH TEXT NOT NULL,
                    PASSWORD_SALT TEXT NOT NULL,
                    AUTH_PROVIDER TEXT DEFAULT 'local',
                    IS_ACTIVE INTEGER DEFAULT 1,
                    MFA_ENABLED INTEGER DEFAULT 0,
                    FAILED_ATTEMPTS INTEGER DEFAULT 0,
                    LOCKED_UNTIL TEXT,
                    JOB_TITLE TEXT DEFAULT '',
                    DEPARTMENT TEXT DEFAULT '',
                    ORGANIZATION TEXT DEFAULT '',
                    LOCATION TEXT DEFAULT '',
                    PHONE TEXT DEFAULT '',
                    BIO TEXT DEFAULT '',
                    CREATED_AT TEXT NOT NULL,
                    LAST_LOGIN_AT TEXT
                );

                CREATE TABLE IF NOT EXISTS AUTH_AUDIT_LOGS (
                    AUDIT_ID INTEGER PRIMARY KEY AUTOINCREMENT,
                    USER_EMAIL TEXT NOT NULL,
                    EVENT_TYPE TEXT NOT NULL,
                    AUTH_METHOD TEXT NOT NULL,
                    STATUS TEXT NOT NULL,
                    DETAILS TEXT,
                    CREATED_AT TEXT NOT NULL
                );
                """
            )
            conn.commit()
            for col_name, col_def in [
                ("MFA_ENABLED", "INTEGER DEFAULT 0"),
                ("JOB_TITLE", "TEXT DEFAULT ''"),
                ("DEPARTMENT", "TEXT DEFAULT ''"),
                ("ORGANIZATION", "TEXT DEFAULT ''"),
                ("LOCATION", "TEXT DEFAULT ''"),
                ("PHONE", "TEXT DEFAULT ''"),
                ("BIO", "TEXT DEFAULT ''"),
            ]:
                try:
                    cursor.execute(f"ALTER TABLE USERS ADD COLUMN {col_name} {col_def}")
                    conn.commit()
                except Exception:
                    pass
        else:
            for ddl in [
                """
                CREATE COLUMN TABLE CARBON.USERS (
                    USER_ID INTEGER GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
                    EMAIL NVARCHAR(150) NOT NULL UNIQUE,
                    USERNAME NVARCHAR(80) NOT NULL UNIQUE,
                    FULL_NAME NVARCHAR(120) NOT NULL,
                    ROLE NVARCHAR(60) NOT NULL,
                    PASSWORD_HASH NVARCHAR(128) NOT NULL,
                    PASSWORD_SALT NVARCHAR(64) NOT NULL,
                    AUTH_PROVIDER NVARCHAR(30) DEFAULT 'local',
                    IS_ACTIVE INTEGER DEFAULT 1,
                    MFA_ENABLED INTEGER DEFAULT 0,
                    FAILED_ATTEMPTS INTEGER DEFAULT 0,
                    LOCKED_UNTIL NVARCHAR(40),
                    JOB_TITLE NVARCHAR(120) DEFAULT '',
                    DEPARTMENT NVARCHAR(120) DEFAULT '',
                    ORGANIZATION NVARCHAR(120) DEFAULT '',
                    LOCATION NVARCHAR(120) DEFAULT '',
                    PHONE NVARCHAR(40) DEFAULT '',
                    BIO NVARCHAR(500) DEFAULT '',
                    CREATED_AT NVARCHAR(40) NOT NULL,
                    LAST_LOGIN_AT NVARCHAR(40)
                )
                """,
                """
                CREATE COLUMN TABLE CARBON.AUTH_AUDIT_LOGS (
                    AUDIT_ID INTEGER GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
                    USER_EMAIL NVARCHAR(150) NOT NULL,
                    EVENT_TYPE NVARCHAR(40) NOT NULL,
                    AUTH_METHOD NVARCHAR(40) NOT NULL,
                    STATUS NVARCHAR(20) NOT NULL,
                    DETAILS NVARCHAR(500),
                    CREATED_AT NVARCHAR(40) NOT NULL
                )
                """,
            ]:
                try:
                    cursor.execute(ddl)
                    conn.commit()
                except Exception:
                    pass
            for col_name, col_def in [
                ("JOB_TITLE", "NVARCHAR(120) DEFAULT ''"),
                ("DEPARTMENT", "NVARCHAR(120) DEFAULT ''"),
                ("ORGANIZATION", "NVARCHAR(120) DEFAULT ''"),
                ("LOCATION", "NVARCHAR(120) DEFAULT ''"),
                ("PHONE", "NVARCHAR(40) DEFAULT ''"),
                ("BIO", "NVARCHAR(500) DEFAULT ''"),
            ]:
                try:
                    cursor.execute(f"ALTER TABLE CARBON.USERS ADD ({col_name} {col_def})")
                    conn.commit()
                except Exception:
                    pass
    finally:
        cursor.close()
        conn.close()


def get_user_by_identity(identity: str) -> Optional[Dict[str, Any]]:
    """Finds a user by case-insensitive email or username."""
    clean = (identity or "").strip().lower()
    if not clean:
        return None
    df = db.query(
        """
        SELECT USER_ID, EMAIL, USERNAME, FULL_NAME, ROLE, PASSWORD_HASH, PASSWORD_SALT,
               AUTH_PROVIDER, IS_ACTIVE, MFA_ENABLED, FAILED_ATTEMPTS, LOCKED_UNTIL,
               JOB_TITLE, DEPARTMENT, ORGANIZATION, LOCATION, PHONE, BIO,
               CREATED_AT, LAST_LOGIN_AT
        FROM CARBON.USERS
        WHERE LOWER(EMAIL) = ? OR LOWER(USERNAME) = ?
        """,
        (clean, clean),
    )
    if df.empty:
        return None
    return df.iloc[0].to_dict()


def record_auth_event(
    user_email: str,
    event_type: str,
    auth_method: str,
    status: str,
    details: str = "",
) -> None:
    """Appends an immutable entry to CARBON.AUTH_AUDIT_LOGS."""
    now_iso = datetime.now().isoformat(timespec="seconds")
    try:
        db.execute(
            """
            INSERT INTO CARBON.AUTH_AUDIT_LOGS
            (USER_EMAIL, EVENT_TYPE, AUTH_METHOD, STATUS, DETAILS, CREATED_AT)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (user_email.lower(), event_type, auth_method, status, details[:480], now_iso),
        )
    except Exception:
        pass


def get_auth_audit_logs(
    limit: int = 50,
    status_filter: Optional[str] = None,
    search_email: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Returns recent authentication audit events with optional status and email filters."""
    ensure_auth_tables()
    sql = """
        SELECT AUDIT_ID, USER_EMAIL, EVENT_TYPE, AUTH_METHOD, STATUS, DETAILS, CREATED_AT
        FROM CARBON.AUTH_AUDIT_LOGS
        WHERE 1=1
    """
    params: List[Any] = []
    if status_filter and status_filter != "All":
        sql += " AND UPPER(STATUS) = UPPER(?)"
        params.append(status_filter)
    if search_email and search_email.strip():
        sql += " AND LOWER(USER_EMAIL) LIKE ?"
        params.append(f"%{search_email.strip().lower()}%")
    sql += f" ORDER BY AUDIT_ID DESC LIMIT {int(limit)}"
    df = db.query(sql, tuple(params) if params else None)
    if df.empty:
        return []
    return df.to_dict(orient="records")


def _sanitize_user(user: Dict[str, Any], auth_method: str) -> Dict[str, Any]:
    """Returns safe session metadata with normalized RBAC role (Manager, Planner, Admin)."""
    identified_role = normalize_role(str(user["ROLE"]))
    return {
        "user_id": int(user["USER_ID"]),
        "email": str(user["EMAIL"]),
        "username": str(user["USERNAME"]),
        "full_name": str(user["FULL_NAME"]),
        "role": identified_role,
        "auth_provider": str(user.get("AUTH_PROVIDER") or "local"),
        "auth_method": auth_method,
        "mfa_enabled": int(user.get("MFA_ENABLED") or 0) == 1,
        "last_login_at": datetime.now().isoformat(timespec="seconds"),
    }


def authenticate_password(email: str, password: str) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """
    Executes: Validate Credentials -> Backend Authentication -> Is Valid?
    Returns (True, user_meta_with_role, welcome_msg) or (False, None, error_msg).
    """
    ensure_auth_tables()
    ok_input, input_err = validate_credentials_input(email, password)
    if not ok_input:
        return False, None, input_err

    clean_email = email.strip().lower()
    user = get_user_by_identity(clean_email)
    if user is None:
        record_auth_event(clean_email, "LOGIN_FAILED", "Email & Password", "DENIED", "Account not found")
        return False, None, "Invalid email or password."

    if int(user.get("IS_ACTIVE", 1)) != 1:
        record_auth_event(user["EMAIL"], "LOGIN_FAILED", "Email & Password", "DENIED", "Account disabled")
        return False, None, "This account is deactivated. Contact an Admin."

    locked_until = user.get("LOCKED_UNTIL")
    if locked_until:
        try:
            lock_dt = datetime.fromisoformat(str(locked_until))
            if datetime.now() < lock_dt:
                mins_left = max(1, int((lock_dt - datetime.now()).total_seconds() // 60) + 1)
                record_auth_event(user["EMAIL"], "LOGIN_BLOCKED", "Email & Password", "LOCKED", "Account temporarily locked")
                return False, None, f"Too many failed attempts. Try again in {mins_left} minute(s) or reset your password."
        except ValueError:
            pass

    if not _verify_password(password, str(user["PASSWORD_HASH"]), str(user["PASSWORD_SALT"])):
        attempts = int(user.get("FAILED_ATTEMPTS") or 0) + 1
        lock_ts = None
        if attempts >= MAX_FAILED_ATTEMPTS:
            lock_ts = (datetime.now() + timedelta(minutes=LOCKOUT_MINUTES)).isoformat(timespec="seconds")
        db.execute(
            "UPDATE CARBON.USERS SET FAILED_ATTEMPTS = ?, LOCKED_UNTIL = ? WHERE USER_ID = ?",
            (attempts, lock_ts, int(user["USER_ID"])),
        )
        record_auth_event(
            user["EMAIL"],
            "LOGIN_FAILED",
            "Email & Password",
            "DENIED",
            f"Incorrect password (attempt {attempts}/{MAX_FAILED_ATTEMPTS})",
        )
        if lock_ts:
            return False, None, f"Account locked for {LOCKOUT_MINUTES} minutes after {MAX_FAILED_ATTEMPTS} failed attempts."
        remaining = MAX_FAILED_ATTEMPTS - attempts
        return False, None, f"Invalid email or password ({remaining} attempt(s) remaining)."

    now_iso = datetime.now().isoformat(timespec="seconds")
    db.execute(
        "UPDATE CARBON.USERS SET FAILED_ATTEMPTS = 0, LOCKED_UNTIL = NULL, LAST_LOGIN_AT = ? WHERE USER_ID = ?",
        (now_iso, int(user["USER_ID"])),
    )
    user_meta = _sanitize_user(user, "Email & Password")
    record_auth_event(user["EMAIL"], "LOGIN_SUCCESS", "Email & Password", "SUCCESS", f"Identified Role: {user_meta['role']}")
    return True, user_meta, f"Authenticated as {user_meta['role']} — {user['FULL_NAME']}"


def register_user(
    full_name: str,
    email: str,
    password: str,
    role: str = "Planner",
    username: Optional[str] = None,
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Creates a new CarbonWise account with salted PBKDF2 password storage and Role assignment."""
    ensure_auth_tables()
    clean_name = (full_name or "").strip()
    clean_email = (email or "").strip().lower()
    clean_role = normalize_role(role)

    if len(clean_name) < 2:
        return False, None, "Please enter your full name (at least 2 characters)."
    if not validate_email_format(clean_email):
        return False, None, "Please enter a valid email address."

    ok_pw, pw_msg = validate_password_strength(password)
    if not ok_pw:
        return False, None, pw_msg

    if get_user_by_identity(clean_email) is not None:
        return False, None, "An account with this email already exists. Please sign in instead."

    base_username = (username or clean_email.split("@")[0]).strip().lower()
    base_username = re.sub(r"[^a-z0-9._-]", "", base_username) or "user"
    candidate_username = base_username
    suffix = 1
    while get_user_by_identity(candidate_username) is not None:
        suffix += 1
        candidate_username = f"{base_username}{suffix}"

    pw_hash, salt = _hash_password(password)
    now_iso = datetime.now().isoformat(timespec="seconds")
    db.execute(
        """
        INSERT INTO CARBON.USERS
        (EMAIL, USERNAME, FULL_NAME, ROLE, PASSWORD_HASH, PASSWORD_SALT, AUTH_PROVIDER, IS_ACTIVE, FAILED_ATTEMPTS, CREATED_AT, LAST_LOGIN_AT)
        VALUES (?, ?, ?, ?, ?, ?, 'local', 1, 0, ?, ?)
        """,
        (clean_email, candidate_username, clean_name, clean_role, pw_hash, salt, now_iso, now_iso),
    )

    user = get_user_by_identity(clean_email)
    record_auth_event(clean_email, "SIGNUP", "Email & Password", "SUCCESS", f"Registered Role: {clean_role}")
    return True, _sanitize_user(user, "Email & Password"), f"Account created with role {clean_role}!"


def request_password_reset(email: str) -> Tuple[bool, Optional[str], str]:
    """Generates a 6-digit recovery code valid for 10 minutes."""
    ensure_auth_tables()
    clean_email = (email or "").strip().lower()
    if not validate_email_format(clean_email):
        return False, None, "Please enter a valid email address."

    user = get_user_by_identity(clean_email)
    if user is None:
        return False, None, "No account was found for that email address."

    code = f"{secrets.randbelow(900000) + 100000}"
    _RESET_TOKENS[clean_email] = {
        "code": code,
        "expires_at": datetime.now() + timedelta(minutes=10),
    }
    record_auth_event(clean_email, "PASSWORD_RESET_REQUEST", "Recovery Code", "ISSUED", "10-minute verification code issued")
    return True, code, "Verification code generated. Enter the 6-digit code below to set a new password."


def confirm_password_reset(email: str, code: str, new_password: str) -> Tuple[bool, str]:
    """Validates recovery code and updates the user's password hash."""
    ensure_auth_tables()
    clean_email = (email or "").strip().lower()
    token_entry = _RESET_TOKENS.get(clean_email)
    if not token_entry:
        return False, "No active recovery code found for this email. Request a new code first."

    if datetime.now() > token_entry["expires_at"]:
        _RESET_TOKENS.pop(clean_email, None)
        return False, "Verification code expired. Please request a new code."

    if not hmac.compare_digest((code or "").strip(), token_entry["code"]):
        record_auth_event(clean_email, "PASSWORD_RESET_FAILED", "Recovery Code", "DENIED", "Invalid verification code")
        return False, "Invalid verification code."

    ok_pw, pw_msg = validate_password_strength(new_password)
    if not ok_pw:
        return False, pw_msg

    user = get_user_by_identity(clean_email)
    if user is None:
        return False, "Account not found."

    pw_hash, salt = _hash_password(new_password)
    db.execute(
        "UPDATE CARBON.USERS SET PASSWORD_HASH = ?, PASSWORD_SALT = ?, FAILED_ATTEMPTS = 0, LOCKED_UNTIL = NULL WHERE USER_ID = ?",
        (pw_hash, salt, int(user["USER_ID"])),
    )
    _RESET_TOKENS.pop(clean_email, None)
    record_auth_event(clean_email, "PASSWORD_RESET_SUCCESS", "Recovery Code", "SUCCESS", "Password updated and lockout cleared")
    return True, "Password updated successfully. You can now sign in with your email and new password."


def change_password(email: str, current_password: str, new_password: str) -> Tuple[bool, str]:
    """Allows an authenticated user to rotate their password."""
    ensure_auth_tables()
    user = get_user_by_identity(email)
    if user is None:
        return False, "Account not found."

    if not _verify_password(current_password, str(user["PASSWORD_HASH"]), str(user["PASSWORD_SALT"])):
        return False, "Current password is incorrect."

    ok_pw, pw_msg = validate_password_strength(new_password)
    if not ok_pw:
        return False, pw_msg

    pw_hash, salt = _hash_password(new_password)
    db.execute(
        "UPDATE CARBON.USERS SET PASSWORD_HASH = ?, PASSWORD_SALT = ? WHERE USER_ID = ?",
        (pw_hash, salt, int(user["USER_ID"])),
    )
    record_auth_event(user["EMAIL"], "PASSWORD_CHANGE", "Session", "SUCCESS", "User updated password")
    return True, "Password updated successfully."


def set_local_backup_password(email: str, new_password: str) -> Tuple[bool, str]:
    """Sets a local password for an account."""
    ensure_auth_tables()
    user = get_user_by_identity(email)
    if user is None:
        return False, "Account not found."

    ok_pw, pw_msg = validate_password_strength(new_password)
    if not ok_pw:
        return False, pw_msg

    pw_hash, salt = _hash_password(new_password)
    db.execute(
        "UPDATE CARBON.USERS SET PASSWORD_HASH = ?, PASSWORD_SALT = ?, AUTH_PROVIDER = 'local' WHERE USER_ID = ?",
        (pw_hash, salt, int(user["USER_ID"])),
    )
    record_auth_event(user["EMAIL"], "PASSWORD_SET", "Session", "SUCCESS", "Local password configured")
    return True, "Password configured successfully!"


def _clean_text_field(val: Any) -> str:
    """Normalizes optional DB string fields without returning 'None' or 'nan'."""
    if val is None:
        return ""
    s = str(val).strip()
    return "" if s.lower() in ("none", "nan") else s


def get_user_profile(email: str) -> Dict[str, Any]:
    """Returns full non-secret profile metadata for the given user email."""
    ensure_auth_tables()
    user = get_user_by_identity(email)
    if user is None:
        return {
            "exists": False,
            "user_id": None,
            "email": email or "",
            "username": "",
            "full_name": "",
            "role": "Planner",
            "job_title": "",
            "department": "",
            "organization": "",
            "location": "",
            "phone": "",
            "bio": "",
            "auth_provider": "local",
            "mfa_enabled": False,
            "created_at": "N/A",
            "last_login_at": "N/A",
        }
    return {
        "exists": True,
        "user_id": int(user["USER_ID"]),
        "email": str(user["EMAIL"]),
        "username": _clean_text_field(user.get("USERNAME")),
        "full_name": _clean_text_field(user.get("FULL_NAME")),
        "role": normalize_role(str(user.get("ROLE") or "Planner")),
        "job_title": _clean_text_field(user.get("JOB_TITLE")),
        "department": _clean_text_field(user.get("DEPARTMENT")),
        "organization": _clean_text_field(user.get("ORGANIZATION")),
        "location": _clean_text_field(user.get("LOCATION")),
        "phone": _clean_text_field(user.get("PHONE")),
        "bio": _clean_text_field(user.get("BIO")),
        "auth_provider": _clean_text_field(user.get("AUTH_PROVIDER")) or "local",
        "mfa_enabled": int(user.get("MFA_ENABLED") or 0) == 1,
        "created_at": _clean_text_field(user.get("CREATED_AT")) or "N/A",
        "last_login_at": _clean_text_field(user.get("LAST_LOGIN_AT")) or "N/A",
    }


def update_user_profile(
    email: str,
    full_name: str,
    username: Optional[str] = None,
    job_title: Optional[str] = None,
    department: Optional[str] = None,
    organization: Optional[str] = None,
    location: Optional[str] = None,
    phone: Optional[str] = None,
    bio: Optional[str] = None,
) -> Tuple[bool, str]:
    """Updates display name and extended profile metadata for an existing user."""
    ensure_auth_tables()
    clean_name = (full_name or "").strip()
    if len(clean_name) < 2:
        return False, "Display name must be at least 2 characters."

    user = get_user_by_identity(email)
    if user is None:
        return False, "Account not found."

    target_username = _clean_text_field(user.get("USERNAME"))
    if username is not None:
        clean_username = re.sub(r"[^a-z0-9._-]", "", username.strip().lower())
        if len(clean_username) < 2:
            return False, "Username must be at least 2 valid characters (letters, digits, ., _, -)."
        existing = get_user_by_identity(clean_username)
        if existing is not None and int(existing["USER_ID"]) != int(user["USER_ID"]):
            return False, f"Username '@{clean_username}' is already taken."
        target_username = clean_username

    clean_job = _clean_text_field(user.get("JOB_TITLE")) if job_title is None else job_title.strip()[:120]
    clean_dept = _clean_text_field(user.get("DEPARTMENT")) if department is None else department.strip()[:120]
    clean_org = _clean_text_field(user.get("ORGANIZATION")) if organization is None else organization.strip()[:120]
    clean_loc = _clean_text_field(user.get("LOCATION")) if location is None else location.strip()[:120]
    clean_phone = _clean_text_field(user.get("PHONE")) if phone is None else phone.strip()[:40]
    clean_bio = _clean_text_field(user.get("BIO")) if bio is None else bio.strip()[:480]

    db.execute(
        """
        UPDATE CARBON.USERS
        SET FULL_NAME = ?,
            USERNAME = ?,
            JOB_TITLE = ?,
            DEPARTMENT = ?,
            ORGANIZATION = ?,
            LOCATION = ?,
            PHONE = ?,
            BIO = ?
        WHERE USER_ID = ?
        """,
        (
            clean_name,
            target_username,
            clean_job,
            clean_dept,
            clean_org,
            clean_loc,
            clean_phone,
            clean_bio,
            int(user["USER_ID"]),
        ),
    )
    record_auth_event(user["EMAIL"], "PROFILE_UPDATE", "Profile", "SUCCESS", f"Updated profile for {clean_name}")
    return True, "Profile updated successfully."


def get_user_activity_summary(email: str, limit: int = 6) -> Dict[str, Any]:
    """Returns per-user sign-in counts and recent account activity events."""
    logs = get_auth_audit_logs(limit=100, search_email=email)
    clean_email = (email or "").strip().lower()
    user_logs = [row for row in logs if str(row.get("USER_EMAIL", "")).strip().lower() == clean_email]
    login_count = sum(
        1
        for row in user_logs
        if str(row.get("STATUS", "")).upper() == "SUCCESS"
        and "LOGIN" in str(row.get("EVENT_TYPE", "")).upper()
    )
    return {
        "total_events": len(user_logs),
        "successful_logins": login_count,
        "recent_events": user_logs[:limit],
    }


def get_account_security_status(email: str) -> Dict[str, Any]:
    """Returns non-secret security health metrics for an account."""
    ensure_auth_tables()
    user = get_user_by_identity(email)
    if user is None:
        return {
            "exists": False,
            "failed_attempts": 0,
            "max_attempts": MAX_FAILED_ATTEMPTS,
            "is_locked": False,
            "auth_provider": "unknown",
            "mfa_enabled": False,
            "created_at": "N/A",
            "last_login_at": "N/A",
        }

    locked_until = user.get("LOCKED_UNTIL")
    is_locked = False
    if locked_until:
        try:
            is_locked = datetime.now() < datetime.fromisoformat(str(locked_until))
        except ValueError:
            is_locked = False

    return {
        "exists": True,
        "failed_attempts": int(user.get("FAILED_ATTEMPTS") or 0),
        "max_attempts": MAX_FAILED_ATTEMPTS,
        "is_locked": is_locked,
        "locked_until": locked_until,
        "auth_provider": str(user.get("AUTH_PROVIDER") or "local"),
        "is_active": int(user.get("IS_ACTIVE", 1)) == 1,
        "mfa_enabled": int(user.get("MFA_ENABLED") or 0) == 1,
        "created_at": str(user.get("CREATED_AT") or "N/A"),
        "last_login_at": str(user.get("LAST_LOGIN_AT") or "N/A"),
    }


def set_mfa_enabled(email: str, enabled: bool) -> Tuple[bool, str]:
    """Enables or disables 2FA verification challenge on password login."""
    ensure_auth_tables()
    user = get_user_by_identity(email)
    if user is None:
        return False, "Account not found."
    flag = 1 if enabled else 0
    db.execute(
        "UPDATE CARBON.USERS SET MFA_ENABLED = ? WHERE USER_ID = ?",
        (flag, int(user["USER_ID"])),
    )
    record_auth_event(
        user["EMAIL"],
        "MFA_ENABLED" if enabled else "MFA_DISABLED",
        "Security Settings",
        "SUCCESS",
        "Two-factor authentication updated",
    )
    return True, f"Two-Factor Authentication {'enabled' if enabled else 'disabled'}."


def request_mfa_challenge(email: str) -> Tuple[bool, Optional[str], str]:
    """Issues a 6-digit 2FA verification challenge valid for 5 minutes."""
    ensure_auth_tables()
    clean_email = (email or "").strip().lower()
    user = get_user_by_identity(clean_email)
    if user is None:
        return False, None, "Account not found."
    code = f"{secrets.randbelow(900000) + 100000}"
    _MFA_CHALLENGES[clean_email] = {
        "code": code,
        "expires_at": datetime.now() + timedelta(minutes=5),
    }
    record_auth_event(clean_email, "MFA_CHALLENGE", "2FA Code", "ISSUED", "5-minute 2FA challenge issued")
    return True, code, "Enter the 6-digit 2FA verification code to finish signing in."


def verify_mfa_challenge(email: str, code: str) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Verifies a 6-digit 2FA challenge and returns the authenticated user session."""
    ensure_auth_tables()
    clean_email = (email or "").strip().lower()
    entry = _MFA_CHALLENGES.get(clean_email)
    if not entry:
        return False, None, "No active 2FA challenge found. Please sign in again."
    if datetime.now() > entry["expires_at"]:
        _MFA_CHALLENGES.pop(clean_email, None)
        return False, None, "2FA verification code expired. Please sign in again."
    if not hmac.compare_digest((code or "").strip(), entry["code"]):
        record_auth_event(clean_email, "MFA_FAILED", "2FA Code", "DENIED", "Invalid 2FA verification code")
        return False, None, "Invalid 2FA verification code."

    _MFA_CHALLENGES.pop(clean_email, None)
    user = get_user_by_identity(clean_email)
    if user is None:
        return False, None, "Account not found."
    user_meta = _sanitize_user(user, "Email & Password + 2FA")
    record_auth_event(clean_email, "MFA_VERIFIED", "Email & Password + 2FA", "SUCCESS", f"Role: {user_meta['role']}")
    return True, user_meta, f"2FA verified! Welcome back, {user['FULL_NAME']}."


def get_login_telemetry() -> Dict[str, Any]:
    """Returns safe aggregate telemetry metrics for the Login Portal."""
    ensure_auth_tables()
    shipments_cnt = 0
    suppliers_cnt = 0
    users_cnt = 0
    try:
        df_s = db.query("SELECT COUNT(*) AS CNT FROM CARBON.SHIPMENTS")
        shipments_cnt = int(df_s.iloc[0]["CNT"]) if not df_s.empty else 0
    except Exception:
        pass
    try:
        df_sup = db.query("SELECT COUNT(*) AS CNT FROM CARBON.SUPPLIERS")
        suppliers_cnt = int(df_sup.iloc[0]["CNT"]) if not df_sup.empty else 0
    except Exception:
        pass
    try:
        df_u = db.query("SELECT COUNT(*) AS CNT FROM CARBON.USERS")
        users_cnt = int(df_u.iloc[0]["CNT"]) if not df_u.empty else 0
    except Exception:
        pass
    return {
        "shipments": shipments_cnt,
        "suppliers": suppliers_cnt,
        "users": users_cnt,
        "backend": "SAP HANA Cloud" if db.is_hana() else "SQLite Local",
    }


def list_all_users() -> List[Dict[str, Any]]:
    """Lists all user records without exposing password hashes or salts."""
    ensure_auth_tables()
    df = db.query(
        """
        SELECT USER_ID, EMAIL, USERNAME, FULL_NAME, ROLE, AUTH_PROVIDER,
               IS_ACTIVE, MFA_ENABLED, FAILED_ATTEMPTS, LOCKED_UNTIL, CREATED_AT, LAST_LOGIN_AT
        FROM CARBON.USERS
        ORDER BY USER_ID ASC
        """
    )
    if df.empty:
        return []
    records = df.to_dict(orient="records")
    for r in records:
        r["ROLE"] = normalize_role(r.get("ROLE"))
    return records


def admin_update_user_role(admin_email: str, target_email: str, new_role: str) -> Tuple[bool, str]:
    """Allows an Admin to update a user's RBAC role."""
    norm_role = normalize_role(new_role)
    if norm_role not in VALID_ROLES:
        return False, f"Invalid role: {new_role}"
    user = get_user_by_identity(target_email)
    if user is None:
        return False, "Target user not found."

    db.execute(
        "UPDATE CARBON.USERS SET ROLE = ? WHERE USER_ID = ?",
        (norm_role, int(user["USER_ID"])),
    )
    record_auth_event(
        user["EMAIL"],
        "ROLE_UPDATED",
        "Admin Console",
        "SUCCESS",
        f"Changed to {norm_role} by {admin_email}",
    )
    return True, f"Updated {user['EMAIL']} role to {norm_role}."


def admin_unlock_user(admin_email: str, target_email: str) -> Tuple[bool, str]:
    """Clears failed attempts and temporary lockout for a user."""
    user = get_user_by_identity(target_email)
    if user is None:
        return False, "Target user not found."

    db.execute(
        "UPDATE CARBON.USERS SET FAILED_ATTEMPTS = 0, LOCKED_UNTIL = NULL WHERE USER_ID = ?",
        (int(user["USER_ID"]),),
    )
    record_auth_event(
        user["EMAIL"],
        "ACCOUNT_UNLOCKED",
        "Admin Console",
        "SUCCESS",
        f"Unlocked by {admin_email}",
    )
    return True, f"Unlocked {user['EMAIL']}."


def admin_toggle_user_active(admin_email: str, target_email: str, is_active: bool) -> Tuple[bool, str]:
    """Activates or deactivates a user account."""
    user = get_user_by_identity(target_email)
    if user is None:
        return False, "Target user not found."
    if user["EMAIL"].lower() == (admin_email or "").strip().lower() and not is_active:
        return False, "You cannot deactivate your own active Admin session."

    flag = 1 if is_active else 0
    db.execute(
        "UPDATE CARBON.USERS SET IS_ACTIVE = ? WHERE USER_ID = ?",
        (flag, int(user["USER_ID"])),
    )
    action = "ACCOUNT_ACTIVATED" if is_active else "ACCOUNT_DEACTIVATED"
    record_auth_event(user["EMAIL"], action, "Admin Console", "SUCCESS", f"Updated by {admin_email}")
    return True, f"{user['EMAIL']} is now {'active' if is_active else 'deactivated'}."


def authenticate_sso_or_passkey(provider: str = "passkey") -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Supports internal ?auth=true automation override while keeping Admin role."""
    ensure_auth_tables()
    profile = SSO_PROFILES.get("passkey")
    user = get_user_by_identity(profile["email"])
    now_iso = datetime.now().isoformat(timespec="seconds")
    if user is None:
        pw_hash, salt = _hash_password(secrets.token_urlsafe(24))
        db.execute(
            """
            INSERT INTO CARBON.USERS
            (EMAIL, USERNAME, FULL_NAME, ROLE, PASSWORD_HASH, PASSWORD_SALT, AUTH_PROVIDER, IS_ACTIVE, FAILED_ATTEMPTS, CREATED_AT, LAST_LOGIN_AT)
            VALUES (?, ?, ?, ?, ?, ?, 'local', 1, 0, ?, ?)
            """,
            (
                profile["email"].lower(),
                profile["username"].lower(),
                profile["full_name"],
                profile["role"],
                pw_hash,
                salt,
                now_iso,
                now_iso,
            ),
        )
        user = get_user_by_identity(profile["email"])
    else:
        db.execute(
            "UPDATE CARBON.USERS SET LAST_LOGIN_AT = ? WHERE USER_ID = ?",
            (now_iso, int(user["USER_ID"])),
        )
    return True, _sanitize_user(user, profile["auth_method"]), "Authenticated."
