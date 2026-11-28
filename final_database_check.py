"""
Final database verification check using unified DatabaseClient.
Works across both SAP HANA Cloud and local SQLite fallback.
"""

from src.db import db

tables = [
    "SUPPLIERS",
    "EMISSION_FACTORS",
    "SHIPMENTS",
    "SHIPMENTS_TRUTH",
    "EMISSION_RESULTS",
    "FORECASTS",
    "ALTERNATIVES",
    "CHAT_LOGS",
    "ALERTS",
    "GOALS",
    "RECOMMENDATIONS_STATE",
]

print("=" * 45)
print("       FINAL CARBON DATABASE CHECK")
print("=" * 45)
print(f"Active Backend: {'SAP HANA Cloud' if db.is_hana() else 'Local SQLite (carbon_local.db)'}")
print("-" * 45)

all_ok = True
for table in tables:
    try:
        df = db.query(f"SELECT COUNT(*) AS CNT FROM CARBON.{table}")
        count = int(df.iloc[0]["CNT"])
        print(f"  ✓ {table:<20}: EXISTS ({count} records)")
    except Exception as e:
        print(f"  ✗ {table:<20}: ERROR / MISSING ({e})")
        all_ok = False

print("-" * 45)
if all_ok:
    print("Database verification status: ALL TABLES OPERATIONAL")
else:
    print("Database verification status: WARNINGS OR ERRORS DETECTED")
print("=" * 45)
