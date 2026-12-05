
import uuid
from datetime import date
from typing import Dict, List
from dotenv import load_dotenv

import streamlit as st
import pandas as pd
import plotly.express as px

from src.db import db
from src.style_loader import inject_css_file


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Carbon Footprint Tracker",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_dotenv()


# ==========================================================
# 2. GREEN AND WHITE DESIGN
# ==========================================================

inject_css_file("styles/standalone_app.css")


# ==========================================================
# 3. DATABASE CONNECTION
# ==========================================================

def get_connection():
    return db.get_connection()


def prepare_sql(query: str) -> str:
    if db.is_hana():
        return query
    return query.replace('"CARBON".', "").replace("CARBON.", "")


# ==========================================================
# 4. LOAD DATABASE TABLES
# ==========================================================

@st.cache_data(ttl=60)
def read_table(table_name: str) -> pd.DataFrame:
    query = f'SELECT * FROM CARBON."{table_name}"'
    dataframe = db.query(query)

    dataframe.columns = [
        str(column).upper().replace("-", "_").replace(" ", "_")
        for column in dataframe.columns
    ]

    return dataframe


# ==========================================================
# 5. LOAD APPLICATION DATA
# ==========================================================

shipments = pd.DataFrame()
suppliers = pd.DataFrame()
emissions = pd.DataFrame()
emission_factors = pd.DataFrame()

try:

    shipments = read_table("SHIPMENTS")
    suppliers = read_table("SUPPLIERS")
    emissions = read_table("EMISSION_RESULTS")
    emission_factors = read_table("EMISSION_FACTORS")

except Exception as error:

    st.error("Unable to connect to database.")

    st.write(
        "Please check your database connection and .env settings."
    )

    st.exception(error)

    st.stop()


# ==========================================================
# 6. SIDEBAR
# ==========================================================

st.sidebar.title("🌱 Carbon Tracker")

st.sidebar.caption(
    "Supply Chain Sustainability Platform"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Shipments",
        "Suppliers",
        "Emission Analysis",
        "Supplier Emission Analysis"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Powered by SAP HANA Cloud" if db.is_hana() else "Powered by Local SQLite Fallback"
)


# ==========================================================
# 7. OVERVIEW
# ==========================================================

if page == "Overview":

    st.title("🌱 Supply Chain Carbon Footprint Tracker")

    st.write(
        "Monitor shipment activities and understand carbon emissions "
        "across your supply chain."
    )

    # Display the saved-shipment confirmation after the page refreshes
    if "saved_shipment_id" in st.session_state:
        st.success(
            f"Shipment {st.session_state.saved_shipment_id} successfully saved!"
        )
        st.success(
            f"Calculated carbon emissions: "
            f"{st.session_state.saved_emissions:,.4f} kg CO₂e"
        )
        del st.session_state.saved_shipment_id
        del st.session_state.saved_emissions

    st.divider()

    # Dashboard metrics
    total_shipments = len(shipments)
    total_suppliers = len(suppliers)
    total_emission_records = len(emissions)

    total_emissions = 0

    if "TOTAL_EMISSIONS_KG" in emissions.columns:

        total_emissions = pd.to_numeric(
            emissions["TOTAL_EMISSIONS_KG"],
            errors="coerce"
        ).sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Shipments",
        f"{total_shipments:,}"
    )

    col2.metric(
        "Total Suppliers",
        f"{total_suppliers:,}"
    )

    col3.metric(
        "Emission Records",
        f"{total_emission_records:,}"
    )

    col4.metric(
        "Total Carbon Emissions",
        f"{total_emissions:,.2f} kg"
    )

    st.divider()


    # ======================================================
    # ADD NEW SHIPMENT FEATURE
    # ======================================================

    st.subheader("📦 Shipment Management")

    if "show_shipment_form" not in st.session_state:

        st.session_state.show_shipment_form = False


    if not st.session_state.show_shipment_form:

        if st.button(
            "➕ Add New Shipment",
            type="primary"
        ):

            st.session_state.show_shipment_form = True

            st.rerun()


    # Show shipment form when button is clicked
    if st.session_state.show_shipment_form:

        st.markdown("### Enter Shipment Details")

        if suppliers.empty:

            st.warning(
                "No suppliers are registered. Please add a supplier first."
            )

        else:

            with st.form("new_shipment_form"):

                st.markdown("#### Basic Information")

                col1, col2 = st.columns(2)

                with col1:

                    shipment_id = st.text_input(
                        "Shipment ID",
                        placeholder="Example: SHP0501"
                    )

                    supplier_names = suppliers[
                        "SUPPLIER_NAME"
                    ].dropna().tolist()

                    selected_supplier = st.selectbox(
                        "Supplier",
                        supplier_names
                    )

                    origin = st.text_input(
                        "Origin",
                        placeholder="Example: Bengaluru"
                    )

                    transport_mode = st.selectbox(
                        "Transport Mode",
                        ["Road", "Rail", "Sea", "Air"]
                    )

                with col2:

                    destination = st.text_input(
                        "Destination",
                        placeholder="Example: Mumbai"
                    )

                    distance = st.number_input(
                        "Distance (km)",
                        min_value=0.0,
                        value=0.0,
                        step=10.0
                    )

                    weight = st.number_input(
                        "Weight (tonnes)",
                        min_value=0.0,
                        value=0.0,
                        step=0.5
                    )

                    fuel = st.number_input(
                        "Fuel consumed (litres)",
                        min_value=0.0,
                        value=0.0,
                        step=1.0
                    )

                shipment_date = st.date_input(
                    "Shipment Date",
                    value=date.today()
                )

                st.info(
                    "Carbon emissions will be calculated automatically "
                    "using the selected transport mode."
                )

                submit_shipment = st.form_submit_button(
                    "Save Shipment",
                    type="primary"
                )

                cancel_shipment = st.form_submit_button(
                    "Cancel"
                )


            # ------------------------------------------------
            # CANCEL FORM
            # ------------------------------------------------

            if cancel_shipment:

                st.session_state.show_shipment_form = False

                st.rerun()


            # ------------------------------------------------
            # SUBMIT SHIPMENT
            # ------------------------------------------------

            if submit_shipment:
                clean_shipment_id = (shipment_id or "").strip()
                clean_origin = (origin or "").strip()
                clean_destination = (destination or "").strip()
                clean_mode = str(transport_mode or "").strip()
                dist_val = float(distance or 0.0)
                weight_val = float(weight or 0.0)
                fuel_val = float(fuel or 0.0)
                shipment_date_str = (
                    shipment_date.isoformat()
                    if isinstance(shipment_date, date)
                    else date.today().isoformat()
                )

                # Basic validation
                if not clean_shipment_id:

                    st.error("Please enter a Shipment ID.")

                elif not selected_supplier:

                    st.error("Please select a supplier.")

                elif not clean_origin:

                    st.error("Please enter the shipment origin.")

                elif not clean_destination:

                    st.error("Please enter the shipment destination.")

                elif not clean_mode:

                    st.error("Please select a transport mode.")

                elif dist_val <= 0:

                    st.error("Distance must be greater than zero.")

                elif weight_val <= 0:

                    st.error("Weight must be greater than zero.")

                else:

                    cursor = None
                    connection = None

                    try:

                        connection = get_connection()
                        cursor = connection.cursor()

                        # Check for duplicate shipment ID
                        cursor.execute(
                            prepare_sql(
                                """
                                SELECT COUNT(*)
                                FROM CARBON.SHIPMENTS
                                WHERE SHIPMENT_ID = ?
                                """
                            ),
                            (clean_shipment_id,)
                        )

                        duplicate_row = cursor.fetchone()
                        duplicate_count = duplicate_row[0] if duplicate_row else 0

                        if duplicate_count > 0:

                            st.error(
                                "This Shipment ID already exists. "
                                "Please enter a unique ID."
                            )

                        else:

                            # Find supplier ID
                            matching_suppliers = suppliers[
                                suppliers["SUPPLIER_NAME"]
                                == selected_supplier
                            ]

                            if matching_suppliers.empty:

                                st.error("Selected supplier was not found.")

                            else:

                                supplier_id = matching_suppliers.iloc[0]["SUPPLIER_ID"]


                                # Find emission factor
                                factor_rows = emission_factors[
                                    emission_factors["TRANSPORT_MODE"]
                                    .astype(str)
                                    .str.strip()
                                    .str.lower()
                                    == clean_mode.lower()
                                ]

                                if factor_rows.empty:

                                    st.error(
                                        "No emission factor found for "
                                        f"{clean_mode}."
                                    )

                                else:

                                    emission_factor = float(
                                        factor_rows.iloc[0]["EMISSION_FACTOR"]
                                    )


                                    # Calculate emissions
                                    total_emissions = (
                                        dist_val
                                        * weight_val
                                        * emission_factor
                                    )

                                    tonne_km = dist_val * weight_val

                                    emissions_per_tonne_km = (
                                        total_emissions / tonne_km
                                        if tonne_km > 0
                                        else 0.0
                                    )


                                    # Generate unique result ID
                                    result_id = (
                                        "RES"
                                        + uuid.uuid4().hex[:12].upper()
                                    )


                                    # Insert shipment
                                    cursor.execute(
                                        prepare_sql(
                                            """
                                            INSERT INTO CARBON.SHIPMENTS
                                            (
                                                SHIPMENT_ID,
                                                SUPPLIER_ID,
                                                ORIGIN,
                                                DESTINATION,
                                                TRANSPORT_MODE,
                                                DISTANCE_KM,
                                                WEIGHT_TONNES,
                                                FUEL_LITRES,
                                                SHIPMENT_DATE
                                            )
                                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                                            """
                                        ),
                                        (
                                            clean_shipment_id,
                                            supplier_id,
                                            clean_origin,
                                            clean_destination,
                                            clean_mode,
                                            dist_val,
                                            weight_val,
                                            fuel_val,
                                            shipment_date_str
                                        )
                                    )


                                    # Insert calculated emissions
                                    cursor.execute(
                                        prepare_sql(
                                            """
                                            INSERT INTO CARBON.EMISSION_RESULTS
                                            (
                                                RESULT_ID,
                                                SHIPMENT_ID,
                                                TOTAL_EMISSIONS_KG,
                                                EMISSIONS_PER_TONNE_KM,
                                                CALCULATION_DATE,
                                                CALCULATION_METHOD
                                            )
                                            VALUES (?, ?, ?, ?, ?, ?)
                                            """
                                        ),
                                        (
                                            result_id,
                                            clean_shipment_id,
                                            round(total_emissions, 4),
                                            round(
                                                emissions_per_tonne_km,
                                                6
                                            ),
                                            date.today().isoformat(),
                                            "Synthetic transport-mode factor"
                                        )
                                    )


                                    # Commit both database changes
                                    connection.commit()


                                    # Clear cached data
                                    read_table.clear()

                                    # Store success details before refreshing the page
                                    st.session_state.saved_shipment_id = clean_shipment_id
                                    st.session_state.saved_emissions = total_emissions
                                    st.session_state.show_shipment_form = False

                                    st.rerun()


                    except Exception as error:

                        if connection is not None:
                            connection.rollback()

                        st.error(
                            "Unable to save shipment. "
                            "Database transaction rolled back."
                        )

                        st.exception(error)

                    finally:

                        if cursor:

                            cursor.close()

                        if connection is not None:

                            connection.close()


    st.divider()


    # ======================================================
    # RECENT SHIPMENTS
    # ======================================================

    st.subheader("Recent Shipments")

    if "SHIPMENT_DATE" in shipments.columns:

        recent_shipments = shipments.sort_values(
            "SHIPMENT_DATE",
            ascending=False,
            key=lambda s: pd.to_datetime(s, errors="coerce")
        ).head(10)

    else:

        recent_shipments = shipments.head(10)

    st.dataframe(
        recent_shipments,
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Emission values are calculated estimates based on "
        "the available project data."
    )


# ==========================================================
# 8. SHIPMENTS PAGE
# ==========================================================

elif page == "Shipments":

    st.title("📦 Shipment Management")

    st.write("View and filter shipment records.")

    st.divider()

    filtered_shipments = shipments.copy()

    st.subheader("Filter Shipments")

    col1, col2, col3 = st.columns(3)


    # Shipment ID filter
    with col1:

        shipment_search = st.text_input(
            "Search Shipment ID"
        )

        if shipment_search:

            filtered_shipments = filtered_shipments[
                filtered_shipments["SHIPMENT_ID"]
                .astype(str)
                .str.contains(
                    shipment_search,
                    case=False,
                    na=False
                )
            ]


    # Supplier filter
    with col2:

        supplier_options = ["All Suppliers"] + sorted(
            suppliers["SUPPLIER_NAME"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        selected_supplier = st.selectbox(
            "Select Supplier",
            supplier_options
        )

        if selected_supplier != "All Suppliers":

            matching_sup_ids = suppliers.loc[
                suppliers["SUPPLIER_NAME"].astype(str)
                == selected_supplier,
                "SUPPLIER_ID"
            ]

            if not matching_sup_ids.empty:
                selected_supplier_id = matching_sup_ids.iloc[0]

                filtered_shipments = filtered_shipments[
                    filtered_shipments["SUPPLIER_ID"].astype(str)
                    == str(selected_supplier_id)
                ]


    # Transport mode filter
    with col3:

        modes = ["All Modes"] + sorted(
            filtered_shipments["TRANSPORT_MODE"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        selected_mode = st.selectbox(
            "Transport Mode",
            modes
        )

        if selected_mode != "All Modes":

            filtered_shipments = filtered_shipments[
                filtered_shipments["TRANSPORT_MODE"].astype(str)
                == selected_mode
            ]


    # Date filter
    if "SHIPMENT_DATE" in filtered_shipments.columns:

        filtered_shipments["SHIPMENT_DATE"] = pd.to_datetime(
            filtered_shipments["SHIPMENT_DATE"],
            errors="coerce"
        )

        valid_dates = filtered_shipments["SHIPMENT_DATE"].dropna()

        if not valid_dates.empty:

            date_range = st.date_input(
                "Shipment Date Range",
                value=(
                    valid_dates.min().date(),
                    valid_dates.max().date()
                )
            )

            if (
                isinstance(date_range, tuple)
                and len(date_range) == 2
            ):

                start_date, end_date = date_range

                filtered_shipments = filtered_shipments[
                    (
                        filtered_shipments["SHIPMENT_DATE"].dt.date
                        >= start_date
                    )
                    &
                    (
                        filtered_shipments["SHIPMENT_DATE"].dt.date
                        <= end_date
                    )
                ]


    st.divider()

    st.subheader("Shipment Records")

    st.metric(
        "Matching Shipments",
        len(filtered_shipments)
    )

    st.dataframe(
        filtered_shipments,
        width="stretch",
        hide_index=True
    )

    csv_data = filtered_shipments.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Shipment Report",
        data=csv_data,
        file_name="shipment_report.csv",
        mime="text/csv"
    )

    # ======================================================
    # EDIT EXISTING SHIPMENT
    # ======================================================

    st.divider()
    st.subheader("✏️ Edit Shipment")

    if shipments.empty:
        st.info("There are no shipments available to edit.")
    else:
        shipment_ids = shipments["SHIPMENT_ID"].dropna().astype(str).tolist()
        selected_edit_id = st.selectbox(
            "Select Shipment ID to Edit",
            shipment_ids,
            key="edit_shipment_selector"
        )

        if selected_edit_id is None:
            st.info("No valid shipment IDs found.")
        else:
            shipment_row = shipments[
                shipments["SHIPMENT_ID"].astype(str) == selected_edit_id
            ].iloc[0]

            supplier_lookup = suppliers.dropna(subset=["SUPPLIER_ID", "SUPPLIER_NAME"])
            supplier_names = supplier_lookup["SUPPLIER_NAME"].astype(str).tolist()
            current_supplier_row = supplier_lookup[
                supplier_lookup["SUPPLIER_ID"].astype(str)
                == str(shipment_row["SUPPLIER_ID"])
            ]

            if current_supplier_row.empty:
                default_supplier_index = 0
            else:
                current_supplier_name = str(
                    current_supplier_row.iloc[0]["SUPPLIER_NAME"]
                )
                default_supplier_index = (
                    supplier_names.index(current_supplier_name)
                    if current_supplier_name in supplier_names else 0
                )

            current_mode = str(shipment_row.get("TRANSPORT_MODE", "Road"))
            mode_options = ["Road", "Rail", "Sea", "Air"]
            mode_index = (
                mode_options.index(current_mode)
                if current_mode in mode_options else 0
            )

            current_date = pd.to_datetime(
                shipment_row.get("SHIPMENT_DATE"), errors="coerce"
            )
            default_date = (
                current_date.date()
                if pd.notna(current_date) else date.today()
            )

            def numeric_value(value) -> float:
                if value is None or pd.isna(value):
                    return 0.0
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return 0.0

            with st.form("edit_shipment_form"):
                edit_col1, edit_col2 = st.columns(2)

                with edit_col1:
                    edit_supplier_name = st.selectbox(
                        "Supplier",
                        supplier_names,
                        index=default_supplier_index,
                        key=f"edit_shipment_supplier_{selected_edit_id}"
                    )
                    edit_origin = st.text_input(
                        "Origin",
                        value=str(shipment_row.get("ORIGIN", "") or ""),
                        key=f"edit_shipment_origin_{selected_edit_id}"
                    )
                    edit_transport_mode = st.selectbox(
                        "Transport Mode",
                        mode_options,
                        index=mode_index,
                        key=f"edit_shipment_mode_{selected_edit_id}"
                    )
                    edit_distance = st.number_input(
                        "Distance (km)",
                        min_value=0.0,
                        value=numeric_value(shipment_row.get("DISTANCE_KM")),
                        step=10.0,
                        key=f"edit_shipment_distance_{selected_edit_id}"
                    )

                with edit_col2:
                    edit_destination = st.text_input(
                        "Destination",
                        value=str(shipment_row.get("DESTINATION", "") or ""),
                        key=f"edit_shipment_destination_{selected_edit_id}"
                    )
                    edit_weight = st.number_input(
                        "Weight (tonnes)",
                        min_value=0.0,
                        value=numeric_value(shipment_row.get("WEIGHT_TONNES")),
                        step=0.5,
                        key=f"edit_shipment_weight_{selected_edit_id}"
                    )
                    edit_fuel = st.number_input(
                        "Fuel consumed (litres)",
                        min_value=0.0,
                        value=numeric_value(shipment_row.get("FUEL_LITRES")),
                        step=1.0,
                        key=f"edit_shipment_fuel_{selected_edit_id}"
                    )
                    edit_date = st.date_input(
                        "Shipment Date",
                        value=default_date,
                        key=f"edit_shipment_date_{selected_edit_id}"
                    )

                save_shipment_changes = st.form_submit_button(
                    "Save Shipment Changes",
                    type="primary"
                )

            if save_shipment_changes:
                clean_edit_supplier = (str(edit_supplier_name) if edit_supplier_name else "").strip()
                clean_edit_origin = (edit_origin or "").strip()
                clean_edit_destination = (edit_destination or "").strip()
                clean_edit_mode = (str(edit_transport_mode) if edit_transport_mode else "").strip()
                edit_dist_val = float(edit_distance or 0.0)
                edit_weight_val = float(edit_weight or 0.0)
                edit_fuel_val = float(edit_fuel or 0.0)
                edit_date_str = (
                    edit_date.isoformat()
                    if isinstance(edit_date, date)
                    else date.today().isoformat()
                )

                if not clean_edit_supplier:
                    st.error("Please select a supplier.")
                elif not clean_edit_origin or not clean_edit_destination:
                    st.error("Origin and destination cannot be empty.")
                elif not clean_edit_mode:
                    st.error("Please select a transport mode.")
                elif edit_dist_val <= 0 or edit_weight_val <= 0:
                    st.error("Distance and weight must be greater than zero.")
                else:
                    cursor = None
                    connection = None
                    try:
                        connection = get_connection()
                        cursor = connection.cursor()

                        matching_edit_suppliers = supplier_lookup[
                            supplier_lookup["SUPPLIER_NAME"].astype(str)
                            == clean_edit_supplier
                        ]
                        if matching_edit_suppliers.empty:
                            st.error("Selected supplier was not found.")
                        else:
                            edit_supplier_id = matching_edit_suppliers.iloc[0]["SUPPLIER_ID"]

                            matching_factor = emission_factors[
                                emission_factors["TRANSPORT_MODE"].astype(str).str.strip().str.lower()
                                == clean_edit_mode.lower()
                            ]

                            if matching_factor.empty:
                                st.error(
                                    f"No emission factor found for {clean_edit_mode}."
                                )
                            else:
                                factor = float(matching_factor.iloc[0]["EMISSION_FACTOR"])
                                updated_emissions = edit_dist_val * edit_weight_val * factor
                                tonne_km = edit_dist_val * edit_weight_val
                                emissions_per_tonne_km = (
                                    updated_emissions / tonne_km if tonne_km else 0.0
                                )

                                cursor.execute(
                                    prepare_sql(
                                        """
                                        UPDATE CARBON.SHIPMENTS
                                        SET SUPPLIER_ID = ?, ORIGIN = ?, DESTINATION = ?,
                                            TRANSPORT_MODE = ?, DISTANCE_KM = ?,
                                            WEIGHT_TONNES = ?, FUEL_LITRES = ?,
                                            SHIPMENT_DATE = ?
                                        WHERE SHIPMENT_ID = ?
                                        """
                                    ),
                                    (
                                        edit_supplier_id,
                                        clean_edit_origin,
                                        clean_edit_destination,
                                        clean_edit_mode,
                                        edit_dist_val,
                                        edit_weight_val,
                                        edit_fuel_val,
                                        edit_date_str,
                                        selected_edit_id
                                    )
                                )

                                cursor.execute(
                                    prepare_sql(
                                        """
                                        SELECT COUNT(*)
                                        FROM CARBON.EMISSION_RESULTS
                                        WHERE SHIPMENT_ID = ?
                                        """
                                    ),
                                    (selected_edit_id,)
                                )
                                existing_row = cursor.fetchone()
                                existing_result_count = existing_row[0] if existing_row else 0

                                if existing_result_count:
                                    cursor.execute(
                                        prepare_sql(
                                            """
                                            UPDATE CARBON.EMISSION_RESULTS
                                            SET TOTAL_EMISSIONS_KG = ?,
                                                EMISSIONS_PER_TONNE_KM = ?,
                                                CALCULATION_DATE = ?,
                                                CALCULATION_METHOD = ?
                                            WHERE SHIPMENT_ID = ?
                                            """
                                        ),
                                        (
                                            round(updated_emissions, 4),
                                            round(emissions_per_tonne_km, 6),
                                            date.today().isoformat(),
                                            "Recalculated after shipment update",
                                            selected_edit_id
                                        )
                                    )
                                else:
                                    cursor.execute(
                                        prepare_sql(
                                            """
                                            INSERT INTO CARBON.EMISSION_RESULTS
                                            (RESULT_ID, SHIPMENT_ID, TOTAL_EMISSIONS_KG,
                                             EMISSIONS_PER_TONNE_KM, CALCULATION_DATE,
                                             CALCULATION_METHOD)
                                            VALUES (?, ?, ?, ?, ?, ?)
                                            """
                                        ),
                                        (
                                            "RES" + uuid.uuid4().hex[:12].upper(),
                                            selected_edit_id,
                                            round(updated_emissions, 4),
                                            round(emissions_per_tonne_km, 6),
                                            date.today().isoformat(),
                                            "Recalculated after shipment update"
                                        )
                                    )

                                connection.commit()
                                read_table.clear()
                                st.success(
                                    f"Shipment {selected_edit_id} updated successfully. "
                                    f"New emissions: {updated_emissions:,.4f} kg CO₂e"
                                )
                                st.rerun()

                    except Exception as error:
                        if connection is not None:
                            connection.rollback()
                        st.error("Unable to update shipment. Changes were rolled back.")
                        st.exception(error)
                    finally:
                        if cursor:
                            cursor.close()
                        if connection is not None:
                            connection.close()


    # ======================================================
    # DELETE EXISTING SHIPMENT
    # ======================================================

    st.divider()
    st.subheader("🗑️ Delete Shipment")

    # Show a confirmation after the page refreshes
    if "deleted_shipment_id" in st.session_state:
        st.success(
            f"Shipment {st.session_state.deleted_shipment_id} "
            "and its associated emission record were deleted."
        )
        del st.session_state.deleted_shipment_id

    if shipments.empty:
        st.info("There are no shipments available to delete.")
    else:
        delete_shipment_ids = (
            shipments["SHIPMENT_ID"].dropna().astype(str).tolist()
        )

        selected_delete_id = st.selectbox(
            "Select Shipment ID to Delete",
            delete_shipment_ids,
            key="delete_shipment_selector"
        )

        if selected_delete_id is None:
            st.info("No valid shipment IDs found.")
        else:
            delete_row = shipments[
                shipments["SHIPMENT_ID"].astype(str) == selected_delete_id
            ].iloc[0]

            st.warning(
                f"You selected shipment **{selected_delete_id}**. "
                "Review the details carefully before deleting."
            )

            preview_columns = [
                column for column in [
                    "SHIPMENT_ID",
                    "SUPPLIER_ID",
                    "ORIGIN",
                    "DESTINATION",
                    "TRANSPORT_MODE",
                    "DISTANCE_KM",
                    "WEIGHT_TONNES",
                    "SHIPMENT_DATE"
                ]
                if column in delete_row.index
            ]

            st.dataframe(
                delete_row[preview_columns].to_frame().T,
                width="stretch",
                hide_index=True
            )

            confirm_delete = st.checkbox(
                f"I understand that shipment {selected_delete_id} "
                "will be permanently deleted.",
                key=f"confirm_delete_shipment_{selected_delete_id}"
            )

            if st.button(
                "Delete Selected Shipment",
                type="primary",
                disabled=not confirm_delete,
                key="delete_selected_shipment_button"
            ):
                cursor = None
                connection = None

                try:
                    connection = get_connection()
                    cursor = connection.cursor()

                    # Delete dependent emission records first
                    cursor.execute(
                        prepare_sql(
                            """
                            DELETE FROM CARBON.EMISSION_RESULTS
                            WHERE SHIPMENT_ID = ?
                            """
                        ),
                        (selected_delete_id,)
                    )

                    # Then delete the shipment itself
                    cursor.execute(
                        prepare_sql(
                            """
                            DELETE FROM CARBON.SHIPMENTS
                            WHERE SHIPMENT_ID = ?
                            """
                        ),
                        (selected_delete_id,)
                    )

                    connection.commit()
                    read_table.clear()

                    st.session_state.deleted_shipment_id = selected_delete_id
                    st.rerun()

                except Exception as error:
                    if connection is not None:
                        connection.rollback()
                    st.error(
                        "Unable to delete shipment. "
                        "The database transaction was rolled back."
                    )
                    st.exception(error)

                finally:
                    if cursor:
                        cursor.close()
                    if connection is not None:
                        connection.close()



# ==========================================================
# 9. SUPPLIERS PAGE
# ==========================================================

elif page == "Suppliers":

    st.title("🏭 Supplier Management")

    st.write("View registered suppliers and their details.")

    # Display confirmation after the page refreshes
    if "saved_supplier_id" in st.session_state:
        st.success(
            f"Supplier {st.session_state.saved_supplier_id} "
            "successfully registered!"
        )
        del st.session_state.saved_supplier_id

    st.divider()

    # Add New Supplier
    st.subheader("🏢 Supplier Registration")

    if "show_supplier_form" not in st.session_state:
        st.session_state.show_supplier_form = False

    if not st.session_state.show_supplier_form:
        if st.button("➕ Add New Supplier", type="primary"):
            st.session_state.show_supplier_form = True
            st.rerun()

    if st.session_state.show_supplier_form:
        with st.form("new_supplier_form"):
            st.markdown("### Enter Supplier Details")

            col1, col2 = st.columns(2)

            with col1:
                supplier_name = st.text_input(
                    "Supplier Name",
                    placeholder="Example: ABC Logistics"
                )
                country = st.text_input(
                    "Country",
                    placeholder="Example: India"
                )

            with col2:
                region = st.text_input(
                    "Region",
                    placeholder="Example: Karnataka"
                )
                sustainability_rating = st.text_input(
                    "Sustainability Rating",
                    placeholder="Example: A, High, or 85"
                )

            submit_supplier = st.form_submit_button(
                "Save Supplier",
                type="primary"
            )
            cancel_supplier = st.form_submit_button("Cancel")

        if cancel_supplier:
            st.session_state.show_supplier_form = False
            st.rerun()

        if submit_supplier:
            clean_sup_name = (supplier_name or "").strip()
            clean_country = (country or "").strip()
            clean_region = (region or "").strip()
            clean_rating = (sustainability_rating or "").strip()

            if not clean_sup_name:
                st.error("Please enter the Supplier Name.")
            elif not clean_country:
                st.error("Please enter the Country.")
            elif not clean_region:
                st.error("Please enter the Region.")
            elif not clean_rating:
                st.error("Please enter the Sustainability Rating.")
            else:
                cursor = None
                connection = None
                try:
                    connection = get_connection()
                    cursor = connection.cursor()

                    # Generate and verify a unique supplier ID
                    supplier_id = "SUP" + uuid.uuid4().hex[:12].upper()
                    cursor.execute(
                        prepare_sql(
                            """SELECT COUNT(*) FROM CARBON.SUPPLIERS
                            WHERE SUPPLIER_ID = ?"""
                        ),
                        (supplier_id,)
                    )
                    count_row = cursor.fetchone()
                    if count_row and count_row[0] > 0:
                        st.error(
                            "Unable to generate a unique Supplier ID. "
                            "Please try again."
                        )
                    else:
                        cursor.execute(
                            prepare_sql(
                                """INSERT INTO CARBON.SUPPLIERS
                                (SUPPLIER_ID, SUPPLIER_NAME, COUNTRY, REGION,
                                 SUSTAINABILITY_RATING)
                                VALUES (?, ?, ?, ?, ?)"""
                            ),
                            (
                                supplier_id,
                                clean_sup_name,
                                clean_country,
                                clean_region,
                                clean_rating
                            )
                        )
                        connection.commit()
                        read_table.clear()

                        st.session_state.saved_supplier_id = supplier_id
                        st.session_state.show_supplier_form = False
                        st.rerun()

                except Exception as error:
                    if connection is not None:
                        connection.rollback()
                    st.error(
                        "Unable to save supplier. "
                        "Database transaction rolled back."
                    )
                    st.exception(error)
                finally:
                    if cursor:
                        cursor.close()
                    if connection is not None:
                        connection.close()

    # ======================================================
    # EDIT EXISTING SUPPLIER
    # ======================================================

    st.divider()
    st.subheader("✏️ Edit Existing Supplier")

    if suppliers.empty:
        st.info("There are no suppliers available to edit.")
    else:
        supplier_lookup = suppliers.dropna(
            subset=["SUPPLIER_ID", "SUPPLIER_NAME"]
        ).copy()

        supplier_lookup["SUPPLIER_ID"] = (
            supplier_lookup["SUPPLIER_ID"].astype(str)
        )
        supplier_lookup["SUPPLIER_NAME"] = (
            supplier_lookup["SUPPLIER_NAME"].astype(str)
        )

        supplier_options: List[Dict[str, str]] = [
            {
                "SUPPLIER_ID": str(row["SUPPLIER_ID"]),
                "SUPPLIER_NAME": str(row["SUPPLIER_NAME"]),
            }
            for _, row in supplier_lookup.iterrows()
        ]

        if not supplier_options:
            st.info("No suppliers with valid IDs are available to edit.")
        else:
            selected_edit_supplier = st.selectbox(
                "Select Supplier to Edit",
                supplier_options,
                format_func=lambda item: (
                    f"{item['SUPPLIER_NAME']} ({item['SUPPLIER_ID']})"
                ),
                key="edit_supplier_selector"
            )
            if not isinstance(selected_edit_supplier, dict):
                st.info("No supplier selected.")
            else:
                selected_supplier_id = selected_edit_supplier["SUPPLIER_ID"]

                supplier_row = supplier_lookup[
                    supplier_lookup["SUPPLIER_ID"] == selected_supplier_id
                ].iloc[0]

                with st.form("edit_supplier_form"):
                    st.markdown("#### Update Supplier Details")

                    edit_supplier_name = st.text_input(
                        "Supplier Name",
                        value=str(supplier_row.get("SUPPLIER_NAME", "") or ""),
                        key=f"edit_supplier_name_{selected_supplier_id}"
                    )
                    edit_country = st.text_input(
                        "Country",
                        value=str(supplier_row.get("COUNTRY", "") or ""),
                        key=f"edit_supplier_country_{selected_supplier_id}"
                    )
                    edit_region = st.text_input(
                        "Region",
                        value=str(supplier_row.get("REGION", "") or ""),
                        key=f"edit_supplier_region_{selected_supplier_id}"
                    )
                    edit_rating = st.text_input(
                        "Sustainability Rating",
                        value=str(
                            supplier_row.get("SUSTAINABILITY_RATING", "") or ""
                        ),
                        key=f"edit_supplier_rating_{selected_supplier_id}"
                    )

                    save_supplier_changes = st.form_submit_button(
                        "Save Supplier Changes",
                        type="primary"
                    )

                if save_supplier_changes:
                    clean_edit_sup_name = (edit_supplier_name or "").strip()
                    clean_edit_country = (edit_country or "").strip()
                    clean_edit_region = (edit_region or "").strip()
                    clean_edit_rating = (edit_rating or "").strip()

                    if not clean_edit_sup_name:
                        st.error("Please enter the Supplier Name.")
                    elif not clean_edit_country:
                        st.error("Please enter the Country.")
                    elif not clean_edit_region:
                        st.error("Please enter the Region.")
                    elif not clean_edit_rating:
                        st.error("Please enter the Sustainability Rating.")
                    else:
                        cursor = None
                        connection = None
                        try:
                            connection = get_connection()
                            cursor = connection.cursor()
                            cursor.execute(
                                prepare_sql(
                                    """
                                    UPDATE CARBON.SUPPLIERS
                                    SET SUPPLIER_NAME = ?,
                                        COUNTRY = ?,
                                        REGION = ?,
                                        SUSTAINABILITY_RATING = ?
                                    WHERE SUPPLIER_ID = ?
                                    """
                                ),
                                (
                                    clean_edit_sup_name,
                                    clean_edit_country,
                                    clean_edit_region,
                                    clean_edit_rating,
                                    selected_supplier_id
                                )
                            )
                            connection.commit()
                            read_table.clear()
                            st.session_state.updated_supplier_id = selected_supplier_id
                            st.rerun()
                        except Exception as error:
                            if connection is not None:
                                connection.rollback()
                            st.error(
                                "Unable to update supplier. "
                                "Database transaction rolled back."
                            )
                            st.exception(error)
                        finally:
                            if cursor:
                                cursor.close()
                            if connection is not None:
                                connection.close()

                if "updated_supplier_id" in st.session_state:
                    st.success(
                        f"Supplier {st.session_state.updated_supplier_id} "
                        "updated successfully!"
                    )
                    del st.session_state.updated_supplier_id

    # ======================================================
    # DELETE EXISTING SUPPLIER
    # ======================================================

    st.divider()
    st.subheader("🗑️ Delete Existing Supplier")

    if "deleted_supplier_id" in st.session_state:
        st.success(
            f"Supplier {st.session_state.deleted_supplier_id} "
            "was deleted successfully."
        )
        del st.session_state.deleted_supplier_id

    if suppliers.empty:
        st.info("There are no suppliers available to delete.")
    else:
        delete_supplier_lookup = suppliers.dropna(
            subset=["SUPPLIER_ID", "SUPPLIER_NAME"]
        ).copy()
        delete_supplier_lookup["SUPPLIER_ID"] = (
            delete_supplier_lookup["SUPPLIER_ID"].astype(str)
        )
        delete_supplier_lookup["SUPPLIER_NAME"] = (
            delete_supplier_lookup["SUPPLIER_NAME"].astype(str)
        )

        delete_supplier_options: List[Dict[str, str]] = [
            {
                "SUPPLIER_ID": str(row["SUPPLIER_ID"]),
                "SUPPLIER_NAME": str(row["SUPPLIER_NAME"]),
            }
            for _, row in delete_supplier_lookup.iterrows()
        ]

        if not delete_supplier_options:
            st.info("No suppliers with valid IDs are available to delete.")
        else:
            selected_delete_supplier = st.selectbox(
                "Select Supplier to Delete",
                delete_supplier_options,
                format_func=lambda item: (
                    f"{item['SUPPLIER_NAME']} ({item['SUPPLIER_ID']})"
                ),
                key="delete_supplier_selector"
            )
            if not isinstance(selected_delete_supplier, dict):
                st.info("No supplier selected.")
            else:
                delete_supplier_id = selected_delete_supplier["SUPPLIER_ID"]

                delete_supplier_row = delete_supplier_lookup[
                    delete_supplier_lookup["SUPPLIER_ID"] == delete_supplier_id
                ].iloc[0]

                supplier_preview_columns = [
                    column for column in [
                        "SUPPLIER_ID", "SUPPLIER_NAME", "COUNTRY",
                        "REGION", "SUSTAINABILITY_RATING"
                    ]
                    if column in delete_supplier_row.index
                ]
                st.dataframe(
                    delete_supplier_row[supplier_preview_columns].to_frame().T,
                    width="stretch",
                    hide_index=True
                )

                # A supplier with shipments cannot be deleted; reassign those
                # shipments first so shipment and emission reports remain valid.
                linked_shipments = shipments[
                    shipments["SUPPLIER_ID"].astype(str) == delete_supplier_id
                ] if "SUPPLIER_ID" in shipments.columns else pd.DataFrame()

                if not linked_shipments.empty:
                    st.warning(
                        f"This supplier has {len(linked_shipments)} linked shipment(s). "
                        "It cannot be deleted yet. Reassign or remove those shipments first."
                    )
                else:
                    confirm_supplier_delete = st.checkbox(
                        f"I understand that supplier {delete_supplier_id} "
                        "will be permanently deleted.",
                        key=f"confirm_delete_supplier_{delete_supplier_id}"
                    )

                    if st.button(
                        "Delete Selected Supplier",
                        type="primary",
                        disabled=not confirm_supplier_delete,
                        key="delete_selected_supplier_button"
                    ):
                        cursor = None
                        connection = None
                        try:
                            connection = get_connection()
                            cursor = connection.cursor()

                            # Recheck linked shipments in the database immediately
                            # before deletion to avoid deleting a newly-used supplier.
                            cursor.execute(
                                prepare_sql(
                                    """SELECT COUNT(*) FROM CARBON.SHIPMENTS
                                       WHERE SUPPLIER_ID = ?"""
                                ),
                                (delete_supplier_id,)
                            )
                            linked_row = cursor.fetchone()
                            linked_count = linked_row[0] if linked_row else 0

                            if linked_count > 0:
                                st.warning(
                                    f"Deletion blocked: this supplier now has "
                                    f"{linked_count} linked shipment(s)."
                                )
                            else:
                                cursor.execute(
                                    prepare_sql(
                                        """DELETE FROM CARBON.SUPPLIERS
                                           WHERE SUPPLIER_ID = ?"""
                                    ),
                                    (delete_supplier_id,)
                                )
                                connection.commit()
                                read_table.clear()
                                st.session_state.deleted_supplier_id = delete_supplier_id
                                st.rerun()

                        except Exception as error:
                            if connection is not None:
                                connection.rollback()
                            st.error(
                                "Unable to delete supplier. "
                                "The database transaction was rolled back."
                            )
                            st.exception(error)
                        finally:
                            if cursor:
                                cursor.close()
                            if connection is not None:
                                connection.close()

    st.divider()

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Registered Suppliers",
        len(suppliers)
    )

    if "SUSTAINABILITY_RATING" in suppliers.columns:

        average_rating = pd.to_numeric(
            suppliers["SUSTAINABILITY_RATING"],
            errors="coerce"
        ).mean()

        col2.metric(
            "Average Sustainability Rating",
            f"{average_rating:.2f}"
            if pd.notna(average_rating)
            else "N/A"
        )


    st.subheader("Supplier Records")

    st.dataframe(
        suppliers,
        width="stretch",
        hide_index=True
    )

    csv_data = suppliers.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Supplier Report",
        data=csv_data,
        file_name="supplier_report.csv",
        mime="text/csv"
    )


# ==========================================================
# 10. EMISSION ANALYSIS
# ==========================================================

elif page == "Emission Analysis":

    st.title("🌍 Carbon Emission Analysis")

    st.write(
        "Analyze calculated emissions from shipment activities."
    )

    st.divider()

    if (
        "TOTAL_EMISSIONS_KG" not in emissions.columns
        or emissions.empty
    ):

        st.warning(
            "No emission records are currently available."
        )

    else:

        emissions["TOTAL_EMISSIONS_KG"] = pd.to_numeric(
            emissions["TOTAL_EMISSIONS_KG"],
            errors="coerce"
        )

        valid_emissions = emissions.dropna(
            subset=["TOTAL_EMISSIONS_KG"]
        )

        if valid_emissions.empty:

            st.warning(
                "No valid emission values are available."
            )

        else:

            total_emissions = valid_emissions[
                "TOTAL_EMISSIONS_KG"
            ].sum()

            average_emissions = valid_emissions[
                "TOTAL_EMISSIONS_KG"
            ].mean()

            highest_emissions = valid_emissions[
                "TOTAL_EMISSIONS_KG"
            ].max()

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Carbon Emissions",
                f"{total_emissions:,.2f} kg"
            )

            col2.metric(
                "Average Emissions per Record",
                f"{average_emissions:,.2f} kg"
            )

            col3.metric(
                "Highest Emission",
                f"{highest_emissions:,.2f} kg"
            )

            st.divider()

            # Enrich emission results with shipment information for analysis.
            # These charts use the existing HANA tables; no sample data is used.
            analysis_data = valid_emissions.copy()

            if "SHIPMENT_ID" in analysis_data.columns and "SHIPMENT_ID" in shipments.columns:
                shipment_details = shipments.copy()
                analysis_data["SHIPMENT_ID"] = analysis_data["SHIPMENT_ID"].astype(str)
                shipment_details["SHIPMENT_ID"] = shipment_details["SHIPMENT_ID"].astype(str)
                shipment_details = shipment_details.drop_duplicates(
                    subset=["SHIPMENT_ID"]
                )
                analysis_data = analysis_data.merge(
                    shipment_details,
                    on="SHIPMENT_ID",
                    how="left",
                    suffixes=("", "_SHIPMENT")
                )

            st.subheader("Emission Insights")

            # 1. Emissions by transport mode
            if "TRANSPORT_MODE" in analysis_data.columns:
                mode_data = analysis_data.dropna(
                    subset=["TRANSPORT_MODE", "TOTAL_EMISSIONS_KG"]
                ).copy()
                if not mode_data.empty:
                    mode_summary = (
                        mode_data.groupby("TRANSPORT_MODE", as_index=False)
                        .agg(TOTAL_EMISSIONS_KG=("TOTAL_EMISSIONS_KG", "sum"))
                        .sort_values("TOTAL_EMISSIONS_KG", ascending=False)
                    )
                    mode_col1, mode_col2 = st.columns(2)
                    with mode_col1:
                        fig_mode = px.bar(
                            mode_summary,
                            x="TRANSPORT_MODE",
                            y="TOTAL_EMISSIONS_KG",
                            title="Total Emissions by Transport Mode",
                            labels={
                                "TRANSPORT_MODE": "Transport Mode",
                                "TOTAL_EMISSIONS_KG": "Emissions (kg CO2e)"
                            },
                            color="TRANSPORT_MODE"
                        )
                        fig_mode.update_layout(
                            plot_bgcolor="white", paper_bgcolor="white",
                            showlegend=False
                        )
                        st.plotly_chart(fig_mode, width="stretch")
                    with mode_col2:
                        # Show shipment count distribution, not emissions again.
                        # Count each shipment once for its transport mode.
                        if "SHIPMENT_ID" in shipments.columns and "TRANSPORT_MODE" in shipments.columns:
                            shipment_mode_data = shipments.dropna(
                                subset=["SHIPMENT_ID", "TRANSPORT_MODE"]
                            ).drop_duplicates(subset=["SHIPMENT_ID"]).copy()

                            shipment_mode_summary = (
                                shipment_mode_data.groupby("TRANSPORT_MODE")
                                .size()
                                .reset_index(name="SHIPMENT_COUNT")
                                .sort_values("SHIPMENT_COUNT", ascending=False)
                            )

                            if not shipment_mode_summary.empty:
                                fig_mode_share = px.pie(
                                    shipment_mode_summary,
                                    names="TRANSPORT_MODE",
                                    values="SHIPMENT_COUNT",
                                    hole=0.45,
                                    title="Shipment Distribution by Transport Mode"
                                )
                                fig_mode_share.update_traces(
                                    textinfo="percent+label"
                                )
                                fig_mode_share.update_layout(
                                    paper_bgcolor="white"
                                )
                                st.plotly_chart(
                                    fig_mode_share,
                                    width="stretch"
                                )
                        else:
                            st.info(
                                "Shipment ID and transport mode are required "
                                "to show shipment distribution."
                            )

            # 2. Monthly emission trend
            if "SHIPMENT_DATE" in analysis_data.columns:
                trend_data = analysis_data.copy()
                trend_data["SHIPMENT_DATE"] = pd.to_datetime(
                    trend_data["SHIPMENT_DATE"], errors="coerce"
                )
                trend_data = trend_data.dropna(
                    subset=["SHIPMENT_DATE", "TOTAL_EMISSIONS_KG"]
                )
                if not trend_data.empty:
                    trend_data["MONTH"] = (
                        trend_data["SHIPMENT_DATE"].dt.to_period("M").astype(str)
                    )
                    monthly_summary = (
                        trend_data.groupby("MONTH", as_index=False)
                        .agg(TOTAL_EMISSIONS_KG=("TOTAL_EMISSIONS_KG", "sum"))
                        .sort_values("MONTH")
                    )
                    fig_monthly = px.line(
                        monthly_summary,
                        x="MONTH",
                        y="TOTAL_EMISSIONS_KG",
                        markers=True,
                        title="Monthly Carbon Emissions Trend",
                        labels={
                            "MONTH": "Month",
                            "TOTAL_EMISSIONS_KG": "Emissions (kg CO2e)"
                        }
                    )
                    fig_monthly.update_layout(
                        plot_bgcolor="white", paper_bgcolor="white"
                    )
                    st.plotly_chart(fig_monthly, width="stretch")

            # 3. Highest-emission suppliers
            if "SUPPLIER_ID" in analysis_data.columns:
                supplier_data = analysis_data.dropna(
                    subset=["SUPPLIER_ID", "TOTAL_EMISSIONS_KG"]
                ).copy()
                if not supplier_data.empty:
                    supplier_summary = (
                        supplier_data.groupby("SUPPLIER_ID", as_index=False)
                        .agg(TOTAL_EMISSIONS_KG=("TOTAL_EMISSIONS_KG", "sum"))
                    )
                    if "SUPPLIER_ID" in suppliers.columns and "SUPPLIER_NAME" in suppliers.columns:
                        supplier_lookup = suppliers[
                            ["SUPPLIER_ID", "SUPPLIER_NAME"]
                        ].drop_duplicates(subset=["SUPPLIER_ID"])
                        supplier_summary = supplier_summary.merge(
                            supplier_lookup, on="SUPPLIER_ID", how="left"
                        )
                        supplier_summary["SUPPLIER_LABEL"] = supplier_summary[
                            "SUPPLIER_NAME"
                        ].fillna(supplier_summary["SUPPLIER_ID"].astype(str))
                    else:
                        supplier_summary["SUPPLIER_LABEL"] = supplier_summary[
                            "SUPPLIER_ID"
                        ].astype(str)
                    supplier_summary = supplier_summary.nlargest(5, "TOTAL_EMISSIONS_KG")
                    fig_suppliers = px.bar(
                        supplier_summary.sort_values("TOTAL_EMISSIONS_KG"),
                        x="TOTAL_EMISSIONS_KG",
                        y="SUPPLIER_LABEL",
                        orientation="h",
                        title="Top 5 Suppliers by Carbon Emissions",
                        labels={
                            "SUPPLIER_LABEL": "Supplier",
                            "TOTAL_EMISSIONS_KG": "Emissions (kg CO2e)"
                        }
                    )
                    fig_suppliers.update_layout(
                        plot_bgcolor="white", paper_bgcolor="white"
                    )
                    st.plotly_chart(fig_suppliers, width="stretch")

            st.divider()

            st.subheader("Top 10 High-Emission Shipments")

            if "SHIPMENT_ID" in valid_emissions.columns:

                top_emissions = valid_emissions.nlargest(
                    10,
                    "TOTAL_EMISSIONS_KG"
                )

                fig = px.bar(
                    top_emissions,
                    x="SHIPMENT_ID",
                    y="TOTAL_EMISSIONS_KG",
                    title="Top 10 Shipments by Carbon Emissions",
                    labels={
                        "SHIPMENT_ID": "Shipment ID",
                        "TOTAL_EMISSIONS_KG": "Emissions (kg)"
                    }
                )

                fig.update_layout(
                    plot_bgcolor="white",
                    paper_bgcolor="white"
                )

                st.plotly_chart(
                    fig,
                    width="stretch"
                )

                highest_row = top_emissions.iloc[0]

                st.subheader("Highest-Emission Shipment")

                st.write(
                    f"**Shipment ID:** "
                    f"{highest_row['SHIPMENT_ID']}"
                )

                st.write(
                    f"**Emissions:** "
                    f"{highest_row['TOTAL_EMISSIONS_KG']:,.2f} kg"
                )


            st.divider()

            st.subheader("All Emission Records")

            st.dataframe(
                valid_emissions,
                width="stretch",
                hide_index=True
            )

            csv_data = valid_emissions.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Emission Report",
                data=csv_data,
                file_name="emission_report.csv",
                mime="text/csv"
            )


# ==========================================================
# 11. SUPPLIER EMISSION ANALYSIS
# ==========================================================

elif page == "Supplier Emission Analysis":

    st.title("🏭 Supplier-wise Emission Analysis")

    st.write(
        "Compare the carbon emissions generated by different suppliers."
    )

    st.divider()

    required_emission_columns = [
        "SHIPMENT_ID",
        "TOTAL_EMISSIONS_KG"
    ]

    required_shipment_columns = [
        "SHIPMENT_ID",
        "SUPPLIER_ID"
    ]

    required_supplier_columns = [
        "SUPPLIER_ID",
        "SUPPLIER_NAME"
    ]

    if (
        not all(
            column in emissions.columns
            for column in required_emission_columns
        )
        or not all(
            column in shipments.columns
            for column in required_shipment_columns
        )
        or not all(
            column in suppliers.columns
            for column in required_supplier_columns
        )
    ):

        st.warning(
            "Required columns for supplier emission analysis are missing."
        )

    else:

        emission_data = emissions.copy()

        shipment_data = shipments.copy()

        supplier_data = suppliers.copy()

        emission_data["TOTAL_EMISSIONS_KG"] = pd.to_numeric(
            emission_data["TOTAL_EMISSIONS_KG"],
            errors="coerce"
        )

        combined_data = pd.merge(
            emission_data,
            shipment_data[
                ["SHIPMENT_ID", "SUPPLIER_ID"]
            ],
            on="SHIPMENT_ID",
            how="inner"
        )

        combined_data = pd.merge(
            combined_data,
            supplier_data,
            on="SUPPLIER_ID",
            how="left"
        )

        combined_data = combined_data.dropna(
            subset=["TOTAL_EMISSIONS_KG"]
        )

        if combined_data.empty:

            st.warning(
                "No matching supplier emission records were found."
            )

        else:

            grouping_columns = [
                "SUPPLIER_ID",
                "SUPPLIER_NAME"
            ]

            optional_columns = [
                "COUNTRY",
                "REGION",
                "SUSTAINABILITY_RATING"
            ]

            for column in optional_columns:

                if column in combined_data.columns:

                    grouping_columns.append(column)


            supplier_summary = (
                combined_data
                .groupby(
                    grouping_columns,
                    dropna=False
                )
                .agg(
                    TOTAL_SHIPMENTS=("SHIPMENT_ID", "nunique"),
                    TOTAL_EMISSIONS_KG=(
                        "TOTAL_EMISSIONS_KG",
                        "sum"
                    )
                )
                .reset_index()
                .sort_values(
                    "TOTAL_EMISSIONS_KG",
                    ascending=False
                )
            )

            total_supplier_emissions = supplier_summary[
                "TOTAL_EMISSIONS_KG"
            ].sum()

            highest_supplier = supplier_summary.iloc[0]

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Suppliers with Emission Records",
                len(supplier_summary)
            )

            col2.metric(
                "Total Supplier Emissions",
                f"{total_supplier_emissions:,.2f} kg"
            )

            col3.metric(
                "Highest-Emission Supplier",
                str(highest_supplier["SUPPLIER_NAME"])
            )

            st.divider()

            st.subheader("Supplier-wise Carbon Emissions")

            fig = px.bar(
                supplier_summary,
                x="SUPPLIER_NAME",
                y="TOTAL_EMISSIONS_KG",
                title="Total Carbon Emissions by Supplier",
                labels={
                    "SUPPLIER_NAME": "Supplier",
                    "TOTAL_EMISSIONS_KG": "Emissions (kg)"
                }
            )

            fig.update_layout(
                plot_bgcolor="white",
                paper_bgcolor="white"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

            st.divider()

            st.subheader("Supplier Emission Details")

            st.dataframe(
                supplier_summary,
                width="stretch",
                hide_index=True
            )

            st.subheader("Highest-Emission Supplier Details")

            st.write(
                f"**Supplier:** "
                f"{highest_supplier['SUPPLIER_NAME']}"
            )

            st.write(
                f"**Total Emissions:** "
                f"{highest_supplier['TOTAL_EMISSIONS_KG']:,.2f} kg"
            )

            st.write(
                f"**Total Shipments:** "
                f"{highest_supplier['TOTAL_SHIPMENTS']}"
            )

            csv_data = supplier_summary.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Supplier Emission Report",
                data=csv_data,
                file_name="supplier_emission_report.csv",
                mime="text/csv"
            )


# ==========================================================
# 12. FOOTER
# ==========================================================

st.divider()

st.caption(
    "ML-Assisted Supply-Chain Carbon Footprint Tracker | "
    "SAP HANA Cloud"
)
