"""
Batch emission calculation script using unified DatabaseClient.
Works seamlessly across both SAP HANA Cloud and local SQLite fallback.
"""

from datetime import date
from src.db import db


def run_emission_calculation():
    print("[Calculation] Starting emission calculation batch...")

    try:
        # Read shipments that have the measurements needed for calculation
        df_shipments = db.query("""
            SELECT
                S.SHIPMENT_ID,
                S.DISTANCE_KM,
                S.WEIGHT_TONNES,
                S.TRANSPORT_MODE,
                E.EMISSION_FACTOR
            FROM CARBON.SHIPMENTS S
            JOIN CARBON.EMISSION_FACTORS E
              ON S.TRANSPORT_MODE = E.TRANSPORT_MODE
            WHERE S.DISTANCE_KM IS NOT NULL
              AND S.WEIGHT_TONNES IS NOT NULL
        """)

        if df_shipments.empty:
            print("[Calculation] No eligible shipments found for calculation.")
            return

        results = []
        for idx, row in df_shipments.iterrows():
            shipment_id = row["SHIPMENT_ID"]
            distance = float(row["DISTANCE_KM"])
            weight = float(row["WEIGHT_TONNES"])
            factor = float(row["EMISSION_FACTOR"])

            emissions = distance * weight * factor
            tonne_km = distance * weight
            emissions_per_tonne_km = emissions / tonne_km if tonne_km > 0 else 0

            results.append((
                f"RES{idx + 1:04d}",
                shipment_id,
                round(emissions, 4),
                round(emissions_per_tonne_km, 6),
                str(date.today()),
                "Synthetic transport-mode factor",
            ))

        # Clear previous results to avoid unique constraint violations in batch re-runs
        db.execute("DELETE FROM CARBON.EMISSION_RESULTS")

        db.execute_many("""
            INSERT INTO CARBON.EMISSION_RESULTS
            (RESULT_ID, SHIPMENT_ID, TOTAL_EMISSIONS_KG,
             EMISSIONS_PER_TONNE_KM, CALCULATION_DATE,
             CALCULATION_METHOD)
            VALUES (?, ?, ?, ?, ?, ?)
        """, results)

        print("[Calculation] Emission calculation completed successfully!")
        print(f"[Calculation] Database Backend: {'SAP HANA Cloud' if db.is_hana() else 'Local SQLite (carbon_local.db)'}")
        print(f"[Calculation] Shipments processed: {len(results)}")
        print("[Calculation] Emission results saved to CARBON.EMISSION_RESULTS")

    except Exception as e:
        print("[Calculation] Emission calculation failed.")
        print(f"Error type: {type(e).__name__}")
        print(f"Error details: {e}")
        raise e


if __name__ == "__main__":
    run_emission_calculation()
