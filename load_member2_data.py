"""
Load Member 2 Data (Alternatives) into SAP HANA Cloud
Member 2 Task - Data Loading for Decision Support and Recommendations
"""

import os
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(__file__).parent
CSV_PATH = DATA_DIR / "alternatives.csv"

HANA_HOST = os.getenv("HANA_HOST")
HANA_PORT = int(os.getenv("HANA_PORT", "443"))
HANA_USER = os.getenv("HANA_USER")
HANA_PASSWORD = os.getenv("HANA_PASSWORD")


def load_alternatives():
    if not CSV_PATH.exists():
        print(f"[ERROR] {CSV_PATH} not found.")
        return

    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} alternative records from {CSV_PATH.name}:")
    print(df.head(3))

    if not HANA_HOST or not HANA_USER or not HANA_PASSWORD:
        print("[NOTICE] HANA credentials not configured in .env.")
        print(f"Dry-run complete. {len(df)} records are ready to load into CARBON.ALTERNATIVES.")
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

        # Insert only the columns matching CARBON.ALTERNATIVES table:
        # ALT_ID, MATERIAL, ALT_SUPPLIER_ID, ALT_MODE, DISTANCE_KM, COST_INR, LEAD_TIME_DAYS
        rows = [
            (
                int(row.ALT_ID),
                str(row.MATERIAL),
                str(row.ALT_SUPPLIER_ID),
                str(row.ALT_MODE),
                float(row.DISTANCE_KM),
                float(row.COST_INR),
                int(row.LEAD_TIME_DAYS),
            )
            for row in df.itertuples(index=False)
        ]

        cursor.executemany(
            """
            UPSERT CARBON.ALTERNATIVES
            (ALT_ID, MATERIAL, ALT_SUPPLIER_ID, ALT_MODE,
             DISTANCE_KM, COST_INR, LEAD_TIME_DAYS)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            WITH PRIMARY KEY
            """,
            rows,
        )

        conn.commit()
        cursor.close()
        print(f"Successfully loaded {len(rows)} records into CARBON.ALTERNATIVES on SAP HANA Cloud!")

    except Exception as e:
        if conn:
            conn.rollback()
        print("Failed to load alternatives into HANA Cloud.")
        print("Error type:", type(e).__name__)
        print("Error details:", str(e))
    finally:
        if conn:
            conn.close()


if __name__ == "__main__":
    load_alternatives()
