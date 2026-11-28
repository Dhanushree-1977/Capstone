import pytest
import pandas as pd
from src.canopy_impact import (
    CANOPY_HORIZON_DATA,
    calibrate_enterprise_impact,
    render_canopy_planetary_impact_globe,
    export_canopy_impact_csv,
)

def test_canopy_horizon_data():
    assert "5 yrs" in CANOPY_HORIZON_DATA
    data_5yr = CANOPY_HORIZON_DATA["5 yrs"]
    assert data_5yr["year"] == "2028"
    assert data_5yr["total"] == "563M"
    assert len(data_5yr["regions"]) == 6

def test_calibrate_enterprise_impact():
    df_sample = pd.DataFrame([
        {"ORIGIN": "Shanghai", "DESTINATION": "Rotterdam", "TRANSPORT_MODE": "Sea", "TOTAL_EMISSIONS_KG": 50000.0},
        {"ORIGIN": "Berlin", "DESTINATION": "Warsaw", "TRANSPORT_MODE": "Rail", "TOTAL_EMISSIONS_KG": 12000.0},
    ])
    result = calibrate_enterprise_impact(df_sample, horizon="5 yrs")
    assert result["year"] == "2028"
    assert "total" in result
    assert len(result["regions"]) == 6

def test_render_canopy_planetary_impact_globe():
    fig, cur = render_canopy_planetary_impact_globe(
        horizon="5 yrs",
        metric_name="GHG emissions avoided",
        perspective="Eurasia & Africa",
        data_source="benchmark",
        height=800,
    )
    assert fig is not None
    assert cur["year"] == "2028"
    assert cur["total"] == "563M"
    assert len(fig.data) > 0

def test_export_canopy_impact_csv():
    data_5yr = CANOPY_HORIZON_DATA["5 yrs"]
    csv_str = export_canopy_impact_csv(data_5yr)
    assert "Europe" in csv_str
    assert "37M" in csv_str
    assert "Horizon_Year" in csv_str
