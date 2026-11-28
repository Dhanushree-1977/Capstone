"""
Quick database verification script using unified DatabaseClient.
"""

from src.db import db

tables = [
    "SUPPLIERS",
    "EMISSION_FACTORS",
    "SHIPMENTS",
    "SHIPMENTS_TRUTH",
    "EMISSION_RESULTS",
]

print("DATABASE VERIFICATION")
print("---------------------")
print(f"Backend: {'SAP HANA' if db.is_hana() else 'SQLite'}")

for table in tables:
    try:
        df = db.query(f"SELECT COUNT(*) AS CNT FROM CARBON.{table}")
        count = int(df.iloc[0]["CNT"])
        print(f"{table}: {count} records")
    except Exception as e:
        print(f"{table}: ERROR ({e})")

df_missing = db.query("""
    SELECT COUNT(*) AS CNT
    FROM CARBON.SHIPMENTS
    WHERE DISTANCE_KM IS NULL
       OR WEIGHT_TONNES IS NULL
       OR FUEL_LITRES IS NULL
""")
missing_count = int(df_missing.iloc[0]["CNT"])
print("Shipments with at least one missing value:", missing_count)
