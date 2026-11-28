"""
Setup Restricted App User (APP_USER) in SAP HANA Cloud
Member 2 Task - SAP HANA Cloud Security & Access Control

Creates APP_USER with restricted permissions:
- Read access (SELECT) on CARBON schema
- Write access (INSERT) on CARBON.CHAT_LOGS
- Write access (INSERT, UPDATE) on CARBON.EMISSION_RESULTS
- Write access (INSERT) on CARBON.FORECASTS
"""

import os
from dotenv import load_dotenv

load_dotenv()

HANA_HOST = os.getenv("HANA_HOST")
HANA_PORT = int(os.getenv("HANA_PORT", "443"))
HANA_USER = os.getenv("HANA_USER", "DBADMIN")
HANA_PASSWORD = os.getenv("HANA_PASSWORD")

APP_USER = os.getenv("APP_USER", "APP_USER")
APP_PASSWORD = os.getenv("APP_PASSWORD", "CarbonAppUser2026!Secure")

SQL_COMMANDS = [
    f'CREATE USER {APP_USER} PASSWORD "{APP_PASSWORD}" NO FORCE_FIRST_PASSWORD_CHANGE;',
    f"GRANT SELECT ON SCHEMA CARBON TO {APP_USER};",
    f"GRANT INSERT ON CARBON.CHAT_LOGS TO {APP_USER};",
    f"GRANT INSERT, UPDATE ON CARBON.EMISSION_RESULTS TO {APP_USER};",
    f"GRANT INSERT ON CARBON.FORECASTS TO {APP_USER};",
]


def setup_app_user():
    if not HANA_HOST or not HANA_PASSWORD:
        print("[NOTICE] HANA credentials not configured in .env.")
        print("SQL script commands for creating the restricted user:")
        for sql in SQL_COMMANDS:
            print(f"  {sql}")
        return

    try:
        from hdbcli import dbapi
    except ImportError:
        print("[ERROR] hdbcli is not installed.")
        return

    conn = None
    try:
        conn = dbapi.connect(
            address=HANA_HOST,
            port=HANA_PORT,
            user=HANA_USER,
            password=HANA_PASSWORD,
            encrypt=True,
            sslValidateCertificate=True,
        )
        cursor = conn.cursor()

        print(f"Connected as {HANA_USER}. Setting up restricted user: {APP_USER}...")

        # Check if user already exists
        cursor.execute("SELECT COUNT(*) FROM SYS.USERS WHERE USER_NAME = ?", (APP_USER,))
        exists = cursor.fetchone()[0] > 0

        if not exists:
            cursor.execute(f'CREATE USER {APP_USER} PASSWORD "{APP_PASSWORD}" NO FORCE_FIRST_PASSWORD_CHANGE;')
            print(f"User {APP_USER} created.")
        else:
            print(f"User {APP_USER} already exists. Applying grants...")

        for grant in SQL_COMMANDS[1:]:
            cursor.execute(grant)
            print(f"Executed: {grant}")

        conn.commit()
        cursor.close()
        print(f"Restricted user {APP_USER} configured successfully with least-privilege access.")

    except Exception as e:
        if conn:
            conn.rollback()
        print("Failed to setup APP_USER.")
        print("Error type:", type(e).__name__)
        print("Error details:", str(e))
    finally:
        if conn:
            conn.close()


if __name__ == "__main__":
    setup_app_user()
