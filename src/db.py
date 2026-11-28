"""
Database Connection and Abstraction Layer
Supports:
  1. SAP HANA Cloud (primary enterprise database using hdbcli)
  2. Local SQLite Fallback (automatically initialized from CSVs if HANA is unreachable,
     ensuring development, testing, and demos can run without stopping)
"""

import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
HANA_HOST = os.getenv("HANA_HOST")
HANA_PORT = int(os.getenv("HANA_PORT", "443"))
HANA_USER = os.getenv("HANA_USER")
HANA_PASSWORD = os.getenv("HANA_PASSWORD")

LOCAL_DB_PATH = BASE_DIR / "carbon_local.db"


class DatabaseClient:
    def __init__(self, prefer_hana: bool = True):
        self.prefer_hana = prefer_hana
        self._is_hana = False
        self._init_backend()

    def _init_backend(self):
        if self.prefer_hana and HANA_HOST and HANA_USER and HANA_PASSWORD:
            try:
                from hdbcli import dbapi
                conn = dbapi.connect(
                    address=HANA_HOST,
                    port=HANA_PORT,
                    user=HANA_USER,
                    password=HANA_PASSWORD,
                    encrypt=True,
                    sslValidateCertificate=True,
                )
                conn.close()
                self._is_hana = True
                print("[DB] Connected to SAP HANA Cloud.")
                return
            except Exception as e:
                print(f"[DB] SAP HANA Cloud connection unavailable ({e}). Falling back to local database.")

        self._is_hana = False
        self._init_local_db()

    def is_hana(self) -> bool:
        return self._is_hana

    def get_connection(self):
        if self._is_hana:
            from hdbcli import dbapi
            return dbapi.connect(
                address=HANA_HOST,
                port=HANA_PORT,
                user=HANA_USER,
                password=HANA_PASSWORD,
                encrypt=True,
                sslValidateCertificate=True,
            )
        else:
            return sqlite3.connect(str(LOCAL_DB_PATH))

    def _init_local_db(self):
        """Initializes local SQLite database mirroring CARBON schema from CSVs."""
        conn = sqlite3.connect(str(LOCAL_DB_PATH))
        cursor = conn.cursor()

        # Create tables
        cursor.executescript("""
            CREATE TABLE IF NOT EXISTS SUPPLIERS (
                SUPPLIER_ID TEXT PRIMARY KEY,
                SUPPLIER_NAME TEXT,
                COUNTRY TEXT,
                REGION TEXT,
                SUSTAINABILITY_RATING TEXT
            );

            CREATE TABLE IF NOT EXISTS EMISSION_FACTORS (
                FACTOR_ID TEXT,
                TRANSPORT_MODE TEXT PRIMARY KEY,
                EMISSION_FACTOR REAL,
                UNIT TEXT,
                SOURCE TEXT
            );

            CREATE TABLE IF NOT EXISTS SHIPMENTS (
                SHIPMENT_ID TEXT PRIMARY KEY,
                SUPPLIER_ID TEXT,
                ORIGIN TEXT,
                DESTINATION TEXT,
                TRANSPORT_MODE TEXT,
                DISTANCE_KM REAL,
                WEIGHT_TONNES REAL,
                FUEL_LITRES REAL,
                SHIPMENT_DATE TEXT,
                FOREIGN KEY (SUPPLIER_ID) REFERENCES SUPPLIERS(SUPPLIER_ID)
            );

            CREATE TABLE IF NOT EXISTS SHIPMENTS_TRUTH (
                SHIPMENT_ID TEXT PRIMARY KEY,
                TRUE_DISTANCE_KM REAL,
                TRUE_WEIGHT_TONNES REAL,
                TRUE_FUEL_LITRES REAL,
                TRUE_EMISSIONS_KG REAL,
                FOREIGN KEY (SHIPMENT_ID) REFERENCES SHIPMENTS(SHIPMENT_ID)
            );

            CREATE TABLE IF NOT EXISTS EMISSION_RESULTS (
                RESULT_ID TEXT PRIMARY KEY,
                SHIPMENT_ID TEXT,
                TOTAL_EMISSIONS_KG REAL,
                EMISSIONS_PER_TONNE_KM REAL,
                CALCULATION_DATE TEXT,
                CALCULATION_METHOD TEXT,
                FOREIGN KEY (SHIPMENT_ID) REFERENCES SHIPMENTS(SHIPMENT_ID)
            );

            CREATE TABLE IF NOT EXISTS FORECASTS (
                FORECAST_ID INTEGER PRIMARY KEY AUTOINCREMENT,
                PERIOD_START TEXT NOT NULL,
                PREDICTED_KG REAL,
                LOWER_KG REAL,
                UPPER_KG REAL,
                MODEL_VERSION TEXT,
                CREATED_AT TEXT
            );

            CREATE TABLE IF NOT EXISTS ALTERNATIVES (
                ALT_ID INTEGER PRIMARY KEY,
                MATERIAL TEXT,
                ALT_SUPPLIER_ID TEXT,
                ALT_MODE TEXT,
                DISTANCE_KM REAL,
                COST_INR REAL,
                LEAD_TIME_DAYS INTEGER
            );

            CREATE TABLE IF NOT EXISTS CHAT_LOGS (
                LOG_ID INTEGER PRIMARY KEY AUTOINCREMENT,
                ASKED_AT TEXT,
                QUESTION TEXT,
                TOOL_USED TEXT,
                ANSWER TEXT,
                RESPONSE_MS INTEGER,
                FEEDBACK INTEGER
            );

            CREATE TABLE IF NOT EXISTS ALERTS (
                ALERT_ID INTEGER PRIMARY KEY AUTOINCREMENT,
                ALERT_TYPE TEXT NOT NULL,
                SEVERITY TEXT NOT NULL,
                TITLE TEXT NOT NULL,
                DESCRIPTION TEXT NOT NULL,
                SUGGESTED_ACTION TEXT,
                RELATED_ENTITY_TYPE TEXT,
                RELATED_ENTITY_ID TEXT,
                STATUS TEXT DEFAULT 'UNREAD',
                CREATED_AT TEXT
            );

            CREATE TABLE IF NOT EXISTS GOALS (
                GOAL_ID INTEGER PRIMARY KEY AUTOINCREMENT,
                GOAL_NAME TEXT NOT NULL,
                TARGET_TYPE TEXT NOT NULL,
                TARGET_VALUE REAL NOT NULL,
                BASELINE_VALUE REAL NOT NULL,
                CURRENT_VALUE REAL NOT NULL,
                START_DATE TEXT NOT NULL,
                TARGET_DATE TEXT NOT NULL,
                STATUS TEXT DEFAULT 'ON_TRACK',
                NOTES TEXT,
                CREATED_AT TEXT
            );

            CREATE TABLE IF NOT EXISTS RECOMMENDATIONS_STATE (
                REC_ID TEXT PRIMARY KEY,
                CATEGORY TEXT NOT NULL,
                TITLE TEXT NOT NULL,
                IMPACT_KG REAL NOT NULL,
                COST_IMPACT_INR REAL NOT NULL,
                FEASIBILITY TEXT NOT NULL,
                STATUS TEXT DEFAULT 'Pending',
                STRATEGY_RATIONALE TEXT,
                UPDATED_AT TEXT
            );
        """)
        conn.commit()

        # Seed from CSV files if empty
        cursor.execute("SELECT COUNT(*) FROM SUPPLIERS")
        if cursor.fetchone()[0] == 0 and (BASE_DIR / "suppliers.csv").exists():
            df = pd.read_csv(BASE_DIR / "suppliers.csv")
            df.to_sql("SUPPLIERS", conn, if_exists="append", index=False)

        cursor.execute("SELECT COUNT(*) FROM EMISSION_FACTORS")
        if cursor.fetchone()[0] == 0 and (BASE_DIR / "emission_factors.csv").exists():
            df = pd.read_csv(BASE_DIR / "emission_factors.csv")
            df.to_sql("EMISSION_FACTORS", conn, if_exists="append", index=False)

        cursor.execute("SELECT COUNT(*) FROM SHIPMENTS")
        if cursor.fetchone()[0] == 0 and (BASE_DIR / "shipments.csv").exists():
            df = pd.read_csv(BASE_DIR / "shipments.csv")
            df.to_sql("SHIPMENTS", conn, if_exists="append", index=False)

        cursor.execute("SELECT COUNT(*) FROM SHIPMENTS_TRUTH")
        if cursor.fetchone()[0] == 0 and (BASE_DIR / "shipments_truth.csv").exists():
            df = pd.read_csv(BASE_DIR / "shipments_truth.csv")
            df.to_sql("SHIPMENTS_TRUTH", conn, if_exists="append", index=False)

        cursor.execute("SELECT COUNT(*) FROM ALTERNATIVES")
        if cursor.fetchone()[0] == 0 and (BASE_DIR / "alternatives.csv").exists():
            df = pd.read_csv(BASE_DIR / "alternatives.csv")
            # Select columns matching schema
            cols = ["ALT_ID", "MATERIAL", "ALT_SUPPLIER_ID", "ALT_MODE", "DISTANCE_KM", "COST_INR", "LEAD_TIME_DAYS"]
            existing_cols = [c for c in cols if c in df.columns]
            df[existing_cols].to_sql("ALTERNATIVES", conn, if_exists="append", index=False)

        cursor.execute("SELECT COUNT(*) FROM EMISSION_RESULTS")
        if cursor.fetchone()[0] == 0:
            # Seed EMISSION_RESULTS from shipments and emission factors
            cursor.execute("""
                SELECT
                    S.SHIPMENT_ID,
                    S.DISTANCE_KM,
                    S.WEIGHT_TONNES,
                    S.TRANSPORT_MODE,
                    E.EMISSION_FACTOR
                FROM SHIPMENTS S
                JOIN EMISSION_FACTORS E
                  ON S.TRANSPORT_MODE = E.TRANSPORT_MODE
                WHERE S.DISTANCE_KM IS NOT NULL
                  AND S.WEIGHT_TONNES IS NOT NULL
            """)
            rows = cursor.fetchall()
            results = []
            for idx, r in enumerate(rows, 1):
                shipment_id, dist, wt, mode, factor = r
                emissions = round(dist * wt * factor, 4)
                per_tonne_km = round(emissions / (dist * wt), 6) if (dist * wt) > 0 else 0
                results.append((
                    f"RES{idx:04d}",
                    shipment_id,
                    emissions,
                    per_tonne_km,
                    "2026-01-01",
                    "Factor-based",
                ))
            if results:
                cursor.executemany("""
                    INSERT INTO EMISSION_RESULTS
                    (RESULT_ID, SHIPMENT_ID, TOTAL_EMISSIONS_KG,
                     EMISSIONS_PER_TONNE_KM, CALCULATION_DATE, CALCULATION_METHOD)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, results)
                conn.commit()

        # Seed initial GOALS if empty
        cursor.execute("SELECT COUNT(*) FROM GOALS")
        if cursor.fetchone()[0] == 0:
            cursor.executescript("""
                INSERT INTO GOALS (GOAL_NAME, TARGET_TYPE, TARGET_VALUE, BASELINE_VALUE, CURRENT_VALUE, START_DATE, TARGET_DATE, STATUS, NOTES, CREATED_AT)
                VALUES
                ('2026 Scope 3 Carbon Reduction', 'REDUCTION_PCT', 20.0, 2513.0, 18.2, '2026-01-01', '2026-12-31', 'ON_TRACK', 'Corporate goal to reduce supply-chain transport emissions by 20% vs 2025 baseline.', '2026-01-01T00:00:00'),
                ('Air Freight Decarbonization Cap', 'EMISSION_CAP_KG', 1200000.0, 2023000.0, 1350000.0, '2026-01-01', '2026-10-31', 'AT_RISK', 'Cap maximum annual air freight footprint under 1,200 tonnes CO2e.', '2026-01-01T00:00:00'),
                ('Electrified Rail Shift Target', 'MODE_SHIFT_PCT', 15.0, 3.5, 9.4, '2026-01-01', '2026-12-31', 'ON_TRACK', 'Shift low-urgency surface routes from diesel road to electrified rail corridors.', '2026-01-01T00:00:00');
            """)
            conn.commit()

        # Seed initial ALERTS if empty
        cursor.execute("SELECT COUNT(*) FROM ALERTS")
        if cursor.fetchone()[0] == 0:
            cursor.executescript("""
                INSERT INTO ALERTS (ALERT_TYPE, SEVERITY, TITLE, DESCRIPTION, SUGGESTED_ACTION, RELATED_ENTITY_TYPE, RELATED_ENTITY_ID, STATUS, CREATED_AT)
                VALUES
                ('ANOMALY', 'Critical', 'Extreme Air Payload Anomaly: SHP0077', 'Shipment SHP0077 generated 58,382 kg CO2e via Air freight (3.8x corridor benchmark).', 'Evaluate immediate modal switch to scheduled road/rail corridor.', 'SHIPMENT', 'SHP0077', 'UNREAD', '2026-11-19T10:30:00'),
                ('SUPPLIER_DETERIORATION', 'High', 'Emission Intensity Spike: Nile Industrial Supply', 'Nile Industrial Supply (SUP006) accounts for 34.2% of total emissions with 82% air modal share.', 'Audit procurement order cadence and mandate rail SLA for non-perishable lots.', 'SUPPLIER', 'SUP006', 'UNREAD', '2026-11-19T11:15:00'),
                ('DATA_QUALITY', 'Medium', '67 Incomplete Shipment Records Detected', 'Missing distance and weight values require ML corridor imputation before reporting.', 'Review and approve automated Random Forest gap-filling pipeline.', 'SYSTEM', 'DATA_QUALITY', 'UNREAD', '2026-11-19T12:00:00'),
                ('BUDGET_WARNING', 'Low', 'Q4 Holiday Air Surcharge Advisory', 'Upcoming Q4 seasonal shipping rush projected to increase air freight footprint by +22%.', 'Pre-book domestic surface freight or consolidate into FCL shipments.', 'FORECAST', 'Q4_SURGE', 'READ', '2026-11-19T09:00:00');
            """)
            conn.commit()

        # Seed initial RECOMMENDATIONS_STATE if empty
        cursor.execute("SELECT COUNT(*) FROM RECOMMENDATIONS_STATE")
        if cursor.fetchone()[0] == 0:
            cursor.executescript("""
                INSERT INTO RECOMMENDATIONS_STATE (REC_ID, CATEGORY, TITLE, IMPACT_KG, COST_IMPACT_INR, FEASIBILITY, STATUS, STRATEGY_RATIONALE, UPDATED_AT)
                VALUES
                ('REC001', 'Transportation', 'Shift Top 10 Long-Haul Air Shipments to Rail Corridors', 542000.0, -38500000.0, 'High', 'Pending', 'Rail produces 0.025 kg CO2e/t-km (95.8% lower than Air) with substantial freight cost savings.', '2026-11-19T12:00:00'),
                ('REC002', 'Supplier Selection', 'Nearshore Dye Sourcing from Shanghai to Mumbai Domestic', 24800.0, -1200000.0, 'High', 'In Progress', 'Domestic road/rail nearshoring eliminates 3,400 km transit and cuts lead time from 18 to 4 days.', '2026-11-19T12:00:00'),
                ('REC003', 'Logistics', 'Consolidate Mumbai-Bengaluru Less-Than-Truckload (LTL) Parcels', 85000.0, -4200000.0, 'High', 'Pending', 'Aggregating partial loads into scheduled Full Truckload (FTL) eliminates empty miles and duplicate journeys.', '2026-11-19T12:00:00'),
                ('REC004', 'Energy Efficiency', 'Contract Euro VI / Electric Heavy Commercial Vehicles for Road Fleet', 120000.0, 650000.0, 'Medium', 'Pending', 'Incentivize road carrier partners to deploy low-emission vehicles on top metro routes.', '2026-11-19T12:00:00'),
                ('REC005', 'Packaging', 'Optimize Packaging Volumetric Weight & Container Fill Rate (>85%)', 64000.0, -2100000.0, 'High', 'Completed', 'Right-sizing shipping cartons reduces cubic meters per payload and maximizes payload capacity.', '2026-11-19T12:00:00'),
                ('REC006', 'Supply Chain Operations', 'Implement Order Smoothing to Eliminate Emergency Q4 Air Surges', 180000.0, -14500000.0, 'Medium', 'Pending', 'Stagger component restocking into Q3 to avoid expedited air freight expediting fees and emissions.', '2026-11-19T12:00:00');
            """)
            conn.commit()

        conn.close()

    def query(self, sql: str, params: Optional[Union[List, Tuple]] = None) -> pd.DataFrame:
        """Executes a query and returns a pandas DataFrame."""
        if not self._is_hana:
            # Replace schema prefix 'CARBON.' for sqlite compatibility
            sql = sql.replace("CARBON.", "")

        conn = self.get_connection()
        try:
            if params:
                df = pd.read_sql_query(sql, conn, params=params)
            else:
                df = pd.read_sql_query(sql, conn)
            return df
        finally:
            conn.close()

    def execute(self, sql: str, params: Optional[Union[List, Tuple]] = None):
        """Executes an INSERT, UPDATE, or DELETE statement."""
        if not self._is_hana:
            sql = sql.replace("CARBON.", "")

        conn = self.get_connection()
        cursor = conn.cursor()
        try:
            if params:
                cursor.execute(sql, params)
            else:
                cursor.execute(sql)
            conn.commit()
            return cursor.lastrowid
        finally:
            cursor.close()
            conn.close()

    def execute_many(self, sql: str, seq_of_params: List[Tuple]):
        """Executes a bulk INSERT or UPDATE statement."""
        if not self._is_hana:
            sql = sql.replace("CARBON.", "")

        conn = self.get_connection()
        cursor = conn.cursor()
        try:
            cursor.executemany(sql, seq_of_params)
            conn.commit()
        finally:
            cursor.close()
            conn.close()


# Global singleton instance
db = DatabaseClient()
