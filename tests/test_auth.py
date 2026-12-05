"""
Tests for CARBONWISE Authentication & Role-Based Access Flow:
  Enter Email & Password -> Validate Credentials -> Backend Authentication
  -> Is Valid? (NO: Show Error | YES: Identify Role [Manager | Planner | Admin])
  -> Role-Based Access -> Dashboard
"""

import unittest
import uuid
from pathlib import Path

from src.auth import (
    admin_toggle_user_active,
    admin_unlock_user,
    admin_update_user_role,
    authenticate_password,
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
    register_user,
    request_mfa_challenge,
    request_password_reset,
    set_local_backup_password,
    set_mfa_enabled,
    update_user_profile,
    validate_credentials_input,
    verify_mfa_challenge,
)
from src.db import db


class TestAuthWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ensure_auth_tables()

    def _unique_email(self, prefix: str = "testuser") -> str:
        return f"{prefix}_{uuid.uuid4().hex[:8]}@carbonwise.ai"

    def _cleanup_user(self, email: str):
        db.execute("DELETE FROM CARBON.USERS WHERE LOWER(EMAIL) = ?", (email.lower(),))
        db.execute("DELETE FROM CARBON.AUTH_AUDIT_LOGS WHERE LOWER(USER_EMAIL) = ?", (email.lower(),))

    def test_validate_credentials_and_role_identification(self):
        # Step: Validate Credentials
        ok_bad_email, err_e = validate_credentials_input("not-an-email", "Pass123!")
        self.assertFalse(ok_bad_email)
        self.assertIn("Invalid email", err_e)

        ok_empty_pw, err_p = validate_credentials_input("user@company.com", "")
        self.assertFalse(ok_empty_pw)
        self.assertIn("password", err_p.lower())

        # Step: Register Manager, Planner, Admin & verify Backend Authentication + Role Identification
        for expected_role in ("Manager", "Planner", "Admin"):
            email = self._unique_email(expected_role.lower())
            try:
                ok_reg, _, _ = register_user(
                    full_name=f"Test {expected_role}",
                    email=email,
                    password="SecurePassword1!",
                    role=expected_role,
                )
                self.assertTrue(ok_reg)

                # Invalid password -> Is Valid? NO -> Show Error
                ok_fail, fail_user, fail_msg = authenticate_password(email, "WrongPass999!")
                self.assertFalse(ok_fail)
                self.assertIsNone(fail_user)
                self.assertIn("Invalid", fail_msg)

                # Valid password -> Is Valid? YES -> Identify Role -> Role-Based Access
                ok_login, user_meta, _ = authenticate_password(email, "SecurePassword1!")
                self.assertTrue(ok_login)
                self.assertEqual(user_meta["role"], expected_role)

                policy = get_role_policy(user_meta["role"])
                self.assertEqual(policy["dashboard_title"], f"{expected_role} Dashboard")
            finally:
                self._cleanup_user(email)

    def test_role_normalization_and_policies(self):
        self.assertEqual(normalize_role("Manager"), "Manager")
        self.assertEqual(normalize_role("Planner"), "Planner")
        self.assertEqual(normalize_role("Admin"), "Admin")
        self.assertEqual(normalize_role("Logistics Planner"), "Planner")
        self.assertEqual(normalize_role("Sustainability Auditor"), "Manager")
        self.assertEqual(normalize_role("Platform Admin"), "Admin")

        self.assertIn("ESG Reports & Data Health", get_role_policy("Manager")["allowed_screens"])
        self.assertNotIn("Shipment Management", get_role_policy("Manager")["allowed_screens"])
        self.assertIn("Shipment Management", get_role_policy("Planner")["allowed_screens"])
        self.assertIsNone(get_role_policy("Admin")["allowed_screens"])

    def test_lockout_and_password_recovery_flow(self):
        email = self._unique_email("lock")
        try:
            ok, _, _ = register_user("Lockout Test", email, "InitialPass1!", role="Planner")
            self.assertTrue(ok)

            for _ in range(5):
                ok_fail, _, _ = authenticate_password(email, "BadPass999!")
                self.assertFalse(ok_fail)

            ok_locked, _, lock_msg = authenticate_password(email, "InitialPass1!")
            self.assertFalse(ok_locked)
            self.assertIn("too many failed attempts", lock_msg.lower())

            sec = get_account_security_status(email)
            self.assertTrue(sec["is_locked"])
            self.assertEqual(sec["failed_attempts"], 5)

            ok_req, code, _ = request_password_reset(email)
            self.assertTrue(ok_req)
            self.assertEqual(len(code), 6)

            ok_bad_code, _ = confirm_password_reset(email, "000000", "NewPass2026!")
            self.assertFalse(ok_bad_code)

            ok_conf, _ = confirm_password_reset(email, code, "NewPass2026!")
            self.assertTrue(ok_conf)

            ok_new, meta, _ = authenticate_password(email, "NewPass2026!")
            self.assertTrue(ok_new)
            self.assertEqual(meta["role"], "Planner")
        finally:
            self._cleanup_user(email)

    def test_profile_password_rotation_and_admin_directory_controls(self):
        admin_email = self._unique_email("adm")
        target_email = self._unique_email("usr")
        try:
            ok_a, _, _ = register_user("Admin User", admin_email, "AdminPass1!", role="Admin")
            ok_t, _, _ = register_user("Planner User", target_email, "UserPass1!", role="Planner")
            self.assertTrue(ok_a and ok_t)

            ok_prof, _ = update_user_profile(target_email, "Updated Planner")
            self.assertTrue(ok_prof)

            ok_bad, _ = change_password(target_email, "WrongOld1!", "NewPass123!")
            self.assertFalse(ok_bad)
            ok_good, _ = change_password(target_email, "UserPass1!", "NewPass123!")
            self.assertTrue(ok_good)

            ok_role, _ = admin_update_user_role(admin_email, target_email, "Manager")
            self.assertTrue(ok_role)
            ok_unlock, _ = admin_unlock_user(admin_email, target_email)
            self.assertTrue(ok_unlock)
            ok_deact, _ = admin_toggle_user_active(admin_email, target_email, False)
            self.assertTrue(ok_deact)
            ok_blocked, _, _ = authenticate_password(target_email, "NewPass123!")
            self.assertFalse(ok_blocked)
            ok_react, _ = admin_toggle_user_active(admin_email, target_email, True)
            self.assertTrue(ok_react)
            ok_restored, restored_meta, _ = authenticate_password(target_email, "NewPass123!")
            self.assertTrue(ok_restored)
            self.assertEqual(restored_meta["role"], "Manager")

            users = list_all_users()
            self.assertTrue(any(u["EMAIL"] == target_email for u in users))
            filtered_logs = get_auth_audit_logs(limit=20, status_filter="SUCCESS", search_email=target_email)
            self.assertGreater(len(filtered_logs), 0)
        finally:
            self._cleanup_user(admin_email)
            self._cleanup_user(target_email)

    def test_2fa_mfa_and_telemetry(self):
        email = self._unique_email("mfa")
        try:
            ok, _, _ = register_user("MFA Tester", email, "StrongPass2026!", role="Manager")
            self.assertTrue(ok)

            strength = evaluate_password_strength("StrongPass2026!")
            self.assertEqual(strength["score"], 100)
            self.assertEqual(strength["label"], "Strong")

            ok_mfa, _ = set_mfa_enabled(email, True)
            self.assertTrue(ok_mfa)
            ok_pw, user_meta, _ = authenticate_password(email, "StrongPass2026!")
            self.assertTrue(ok_pw)
            self.assertTrue(user_meta["mfa_enabled"])

            ok_ch, ch_code, _ = request_mfa_challenge(email)
            self.assertTrue(ok_ch)
            ok_bad_ch, _, _ = verify_mfa_challenge(email, "000000")
            self.assertFalse(ok_bad_ch)
            ok_good_ch, ch_user, _ = verify_mfa_challenge(email, ch_code)
            self.assertTrue(ok_good_ch)
            self.assertEqual(ch_user["role"], "Manager")

            ok_set, _ = set_local_backup_password(email, "BackupPass1!")
            self.assertTrue(ok_set)

            telemetry = get_login_telemetry()
            self.assertGreaterEqual(telemetry["shipments"], 0)
            self.assertGreaterEqual(telemetry["users"], 1)
        finally:
            self._cleanup_user(email)

    def test_streamlit_end_to_end_login_flowchart(self):
        from streamlit.testing.v1 import AppTest

        email = self._unique_email("flow")
        try:
            ok, _, _ = register_user("Flow Manager", email, "ManagerPass1!", role="Manager")
            self.assertTrue(ok)

            app_path = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
            at = AppTest.from_file(app_path, default_timeout=25)
            at.run()

            # Step 1: Login Page blocks unauthenticated user
            self.assertFalse(at.session_state["authenticated"])
            self.assertEqual(len(at.sidebar.radio), 0)

            # Step 2: Enter invalid credentials -> Is Valid? NO -> Show Error
            at.text_input(key="signin_email").set_value(email)
            at.text_input(key="signin_password").set_value("WrongPass1!")
            next(b for b in at.button if b.form_id == "carbonwise_login_form").click().run()
            self.assertFalse(at.session_state["authenticated"])
            self.assertGreater(len(at.error), 0)

            # Step 3: Enter valid credentials -> Identify Role (Manager) -> Role-Based Dashboard
            at.text_input(key="signin_email").set_value(email)
            at.text_input(key="signin_password").set_value("ManagerPass1!")
            next(b for b in at.button if b.form_id == "carbonwise_login_form").click().run()
            self.assertTrue(at.session_state["authenticated"])
            self.assertEqual(at.session_state["auth_role"], "Manager")
            self.assertEqual(len(at.sidebar.radio), 1)
            # Manager sees Manager Dashboard & allowed screens only
            self.assertIn("ESG Reports & Data Health", at.sidebar.radio[0].options)
            self.assertIn("My Profile", at.sidebar.radio[0].options)
            self.assertNotIn("Shipment Management", at.sidebar.radio[0].options)

            # Open My Profile via sidebar Profile button & update extended profile details
            next(b for b in at.sidebar.button if b.key == "sidebar_open_profile_btn").click().run()
            self.assertEqual(at.sidebar.radio[0].value, "My Profile")
            at.text_input(key="prof_job_title").set_value("ESG Director")
            at.text_input(key="prof_department").set_value("Sustainability")
            at.text_input(key="prof_location").set_value("Bengaluru")
            next(b for b in at.button if b.form_id == "profile_details_form").click().run()

            prof = get_user_profile(email)
            self.assertEqual(prof["job_title"], "ESG Director")
            self.assertEqual(prof["department"], "Sustainability")
            self.assertEqual(prof["location"], "Bengaluru")
            activity = get_user_activity_summary(email)
            self.assertGreaterEqual(activity["successful_logins"], 1)

            # Step 4: Sign out returns to Login Page
            next(b for b in at.sidebar.button if b.key == "sidebar_signout_btn").click().run()
            self.assertFalse(at.session_state["authenticated"])
            self.assertEqual(len(at.sidebar.radio), 0)
        finally:
            self._cleanup_user(email)


if __name__ == "__main__":
    unittest.main()
