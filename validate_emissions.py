import os
from src.db import db

try:
    df1 = db.query("""
        SELECT
            COUNT(*) AS RESULT_COUNT,
            COUNT(DISTINCT SHIPMENT_ID) AS UNIQUE_SHIPMENTS,
            MIN(TOTAL_EMISSIONS_KG) AS MIN_EMISSIONS,
            MAX(TOTAL_EMISSIONS_KG) AS MAX_EMISSIONS,
            SUM(TOTAL_EMISSIONS_KG) AS TOTAL_EMISSIONS
        FROM CARBON.EMISSION_RESULTS
    """)

    result = df1.iloc[0]

    print("EMISSION VALIDATION")
    print("-------------------")
    print("Total results:", result['RESULT_COUNT'])
    print("Unique shipments:", result['UNIQUE_SHIPMENTS'])
    print("Minimum emissions (kg CO2e):", result['MIN_EMISSIONS'])
    print("Maximum emissions (kg CO2e):", result['MAX_EMISSIONS'])
    print("Total emissions (kg CO2e):", result['TOTAL_EMISSIONS'])

    df2 = db.query("""
        SELECT COUNT(*) AS ORPHAN_COUNT
        FROM CARBON.EMISSION_RESULTS R
        LEFT JOIN CARBON.SHIPMENTS S
          ON R.SHIPMENT_ID = S.SHIPMENT_ID
        WHERE S.SHIPMENT_ID IS NULL
    """)

    print("Results without matching shipments:", df2.iloc[0]['ORPHAN_COUNT'])
except Exception as e:
    print(f"Validation Error: {e}")
