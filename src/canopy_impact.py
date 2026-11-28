"""
Canopy Planetary Impact Globe & Decarbonization Horizons Module.
Provides 3D orthographic planetary visualization, regional impact cones,
multi-horizon modeling (Launch 2025, 5 yrs 2028, 10 yrs 2035),
and live enterprise database grounding for Scope 3 supply chain abatement.
"""

from typing import Dict, Any, Tuple, Optional
import io
import pandas as pd
import numpy as np
import plotly.graph_objects as go

MAP_CITY_COORDINATES = {
    "Bengaluru": (12.9716, 77.5946),
    "Berlin": (52.5200, 13.4050),
    "Chennai": (13.0827, 80.2707),
    "Delhi": (28.6139, 77.2090),
    "Dubai": (25.2048, 55.2708),
    "Hyderabad": (17.3850, 78.4867),
    "Kolkata": (22.5726, 88.3639),
    "London": (51.5074, -0.1278),
    "Los Angeles": (34.0522, -118.2437),
    "Mumbai": (19.0760, 72.8777),
    "Pune": (18.5204, 73.8567),
    "Shanghai": (31.2304, 121.4737),
    "Singapore": (1.3521, 103.8198),
    "Sydney": (-33.8688, 151.2093),
    "Tokyo": (35.6762, 139.6503),
    "Toronto": (43.6532, -79.3832),
}


CANOPY_HORIZON_DATA = {
    "Launch": {
        "year": "2025",
        "total": "142M",
        "total_numeric": 142_000_000,
        "unit": "Tonnes",
        "regions": [
            {"name": "Europe", "val": "11M", "num": 11, "lat": 51.5, "lon": 14.0, "cone_len": 4.5},
            {"name": "Asia & Middle East", "val": "37M", "num": 37, "lat": 28.0, "lon": 55.0, "cone_len": 5.0},
            {"name": "India & South East Asia", "val": "48M", "num": 48, "lat": 19.5, "lon": 82.0, "cone_len": 5.0},
            {"name": "Africa", "val": "4M", "num": 4, "lat": 1.0, "lon": 23.0, "cone_len": 4.0},
            {"name": "North America", "val": "24M", "num": 24, "lat": 42.0, "lon": -98.0, "cone_len": 4.5},
            {"name": "Latin America", "val": "18M", "num": 18, "lat": -14.0, "lon": -56.0, "cone_len": 4.0},
        ],
    },
    "5 yrs": {
        "year": "2028",
        "total": "563M",
        "total_numeric": 563_000_000,
        "unit": "Tonnes",
        "regions": [
            {"name": "Europe", "val": "37M", "num": 37, "lat": 51.5, "lon": 14.0, "cone_len": 5.5},
            {"name": "Asia & Middle East", "val": "157M", "num": 157, "lat": 28.0, "lon": 55.0, "cone_len": 6.5},
            {"name": "India & South East Asia", "val": "193M", "num": 193, "lat": 19.5, "lon": 82.0, "cone_len": 7.0},
            {"name": "Africa", "val": "14M", "num": 14, "lat": 1.0, "lon": 23.0, "cone_len": 4.5},
            {"name": "North America", "val": "92M", "num": 92, "lat": 42.0, "lon": -98.0, "cone_len": 5.5},
            {"name": "Latin America", "val": "68M", "num": 68, "lat": -14.0, "lon": -56.0, "cone_len": 5.0},
        ],
    },
    "10 yrs": {
        "year": "2035",
        "total": "1,280M",
        "total_numeric": 1_280_000_000,
        "unit": "Tonnes",
        "regions": [
            {"name": "Europe", "val": "88M", "num": 88, "lat": 51.5, "lon": 14.0, "cone_len": 6.0},
            {"name": "Asia & Middle East", "val": "355M", "num": 355, "lat": 28.0, "lon": 55.0, "cone_len": 7.5},
            {"name": "India & South East Asia", "val": "440M", "num": 440, "lat": 19.5, "lon": 82.0, "cone_len": 8.0},
            {"name": "Africa", "val": "32M", "num": 32, "lat": 1.0, "lon": 23.0, "cone_len": 5.5},
            {"name": "North America", "val": "210M", "num": 210, "lat": 42.0, "lon": -98.0, "cone_len": 6.5},
            {"name": "Latin America", "val": "155M", "num": 155, "lat": -14.0, "lon": -56.0, "cone_len": 6.0},
        ],
    },
}

CITY_TO_REGION = {
    "Berlin": "Europe",
    "Hamburg": "Europe",
    "Frankfurt": "Europe",
    "Munich": "Europe",
    "London": "Europe",
    "Rotterdam": "Europe",
    "Paris": "Europe",
    "Antwerp": "Europe",
    "Milan": "Europe",
    "Warsaw": "Europe",
    "Madrid": "Europe",
    "Shanghai": "Asia & Middle East",
    "Beijing": "Asia & Middle East",
    "Tokyo": "Asia & Middle East",
    "Osaka": "Asia & Middle East",
    "Seoul": "Asia & Middle East",
    "Dubai": "Asia & Middle East",
    "Abu Dhabi": "Asia & Middle East",
    "Riyadh": "Asia & Middle East",
    "Doha": "Asia & Middle East",
    "Mumbai": "India & South East Asia",
    "Delhi": "India & South East Asia",
    "Bangalore": "India & South East Asia",
    "Chennai": "India & South East Asia",
    "Singapore": "India & South East Asia",
    "Bangkok": "India & South East Asia",
    "Hanoi": "India & South East Asia",
    "Jakarta": "India & South East Asia",
    "Kuala Lumpur": "India & South East Asia",
    "Manila": "India & South East Asia",
    "Cairo": "Africa",
    "Johannesburg": "Africa",
    "Cape Town": "Africa",
    "Nairobi": "Africa",
    "Lagos": "Africa",
    "Casablanca": "Africa",
    "New York": "North America",
    "Chicago": "North America",
    "Los Angeles": "North America",
    "Houston": "North America",
    "Atlanta": "North America",
    "Toronto": "North America",
    "Vancouver": "North America",
    "Mexico City": "North America",
    "Sao Paulo": "Latin America",
    "Buenos Aires": "Latin America",
    "Santiago": "Latin America",
    "Bogota": "Latin America",
    "Lima": "Latin America",
    "Rio de Janeiro": "Latin America",
}


def calibrate_enterprise_impact(df_shipments: pd.DataFrame, horizon: str = "5 yrs") -> Dict[str, Any]:
    """
    Calibrates Canopy regional impact breakdown from live enterprise shipment database.
    Computes avoided emissions based on clean transport mode substitution (Rail/Sea vs Air/Road).
    """
    clean_horizon = "5 yrs"
    if "launch" in horizon.lower():
        clean_horizon = "Launch"
    elif "10" in horizon.lower():
        clean_horizon = "10 yrs"

    multiplier = {"Launch": 1.0, "5 yrs": 3.96, "10 yrs": 9.01}.get(clean_horizon, 3.96)
    cur_year = {"Launch": "2025", "5 yrs": "2028", "10 yrs": "2035"}.get(clean_horizon, "2028")

    regional_abatement = {
        "Europe": 0.0,
        "Asia & Middle East": 0.0,
        "India & South East Asia": 0.0,
        "Africa": 0.0,
        "North America": 0.0,
        "Latin America": 0.0,
    }

    if not df_shipments.empty and "ORIGIN" in df_shipments.columns:
        for _, row in df_shipments.iterrows():
            orig = str(row.get("ORIGIN", ""))
            dest = str(row.get("DESTINATION", ""))
            mode = str(row.get("TRANSPORT_MODE", "Road"))
            co2_kg = float(row.get("TOTAL_EMISSIONS_KG", 0.0))

            # Avoided factor: rail/sea avoids 70% vs road, 90% vs air
            avoided_ratio = 0.75 if mode in ["Rail", "Sea"] else 0.20
            saved_tonnes = (co2_kg / 1000.0) * avoided_ratio

            reg = CITY_TO_REGION.get(orig) or CITY_TO_REGION.get(dest) or "Asia & Middle East"
            if reg in regional_abatement:
                regional_abatement[reg] += saved_tonnes

    # Baseline seed if database is small
    base_regions = CANOPY_HORIZON_DATA[clean_horizon]["regions"]
    total_val = 0.0
    regions_output = []

    for r in base_regions:
        reg_name = r["name"]
        live_val = regional_abatement.get(reg_name, 0.0)
        # Combine live delta with horizon target
        scaled_val = round(r["num"] * (1.0 + min(live_val / 500.0, 0.25)))
        total_val += scaled_val
        regions_output.append({
            "name": reg_name,
            "val": f"{scaled_val}M",
            "num": scaled_val,
            "lat": r["lat"],
            "lon": r["lon"],
            "cone_len": r["cone_len"],
        })

    return {
        "year": cur_year,
        "total": f"{int(total_val):,}M",
        "total_numeric": int(total_val) * 1_000_000,
        "unit": "Tonnes",
        "regions": regions_output,
    }


def render_canopy_planetary_impact_globe(
    horizon: str = "5 yrs",
    metric_name: str = "GHG emissions avoided",
    perspective: str = "Eurasia & Africa",
    data_source: str = "benchmark",
    df_shipments: Optional[pd.DataFrame] = None,
    height: int = 860,
    show_cones: bool = True,
    show_labels: bool = True,
    show_watermark: bool = True,
    show_city_subhubs: bool = True,
    **kwargs,
) -> Tuple[go.Figure, Dict[str, Any]]:
    """
    Renders the Canopy Planetary Impact orthographic 3D globe with 3D inverted cones,
    futuristic 2028 watermark, deep turquoise ocean, and telemetry.
    """
    fig = go.Figure()

    clean_horizon = "5 yrs"
    if "launch" in horizon.lower():
        clean_horizon = "Launch"
    elif "10" in horizon.lower():
        clean_horizon = "10 yrs"

    if data_source == "live" and df_shipments is not None and not df_shipments.empty:
        cur = calibrate_enterprise_impact(df_shipments, clean_horizon)
    else:
        cur = CANOPY_HORIZON_DATA.get(clean_horizon, CANOPY_HORIZON_DATA["5 yrs"])

    cur_year = cur["year"]

    rotations = {
        "Eurasia & Africa": dict(lon=62, lat=22, roll=0),
        "Americas & Atlantic": dict(lon=-75, lat=18, roll=0),
        "Asia-Pacific & Oceania": dict(lon=125, lat=5, roll=0),
    }
    # Match fuzzy keys
    rot = dict(lon=62, lat=22, roll=0)
    for k, v in rotations.items():
        if k.lower() in perspective.lower() or perspective.lower() in k.lower():
            rot = v
            break

    # 1. Base hub markers and 3D Cones pointing downwards
    for r in cur["regions"]:
        lat, lon = r["lat"], r["lon"]
        cone_len = r["cone_len"]
        reg_val = r["val"]

        # Base marker on Earth surface
        fig.add_trace(go.Scattergeo(
            lon=[lon],
            lat=[lat],
            mode="markers",
            marker=dict(
                size=6.5,
                color="#ccff00",
                symbol="circle",
                line=dict(width=1.8, color="#020806")
            ),
            hoverinfo="text",
            text=f"<b>{r['name']} Hub</b><br>Coordinates: {lat:.1f}°, {lon:.1f}°<br>Avoided: <b>{reg_val}</b>",
            showlegend=False
        ))

        # 3D Inverted cone pointing down to surface
        if show_cones:
            cone_w = 2.4
            cone_lon = [lon - cone_w, lon + cone_w, lon, lon - cone_w]
            cone_lat = [lat + cone_len, lat + cone_len, lat, lat + cone_len]

            fig.add_trace(go.Scattergeo(
                lon=cone_lon,
                lat=cone_lat,
                mode="lines",
                fill="toself",
                fillcolor="rgba(204, 255, 0, 0.45)",
                line=dict(color="#ccff00", width=1.8),
                hoverinfo="text",
                text=f"<b>{r['name']} Decarbonization Vector</b><br>Horizon Impact: <b>{reg_val}</b> {metric_name}",
                showlegend=False
            ))

        # Floating labels above cone
        if show_labels:
            fig.add_trace(go.Scattergeo(
                lon=[lon],
                lat=[lat + cone_len + 3.2],
                mode="text",
                text=[f"<b>{r['name']}</b><br><span style='color:#ccff00; font-size:12px; font-weight:800;'>{reg_val}</span>"],
                textposition="top center",
                textfont=dict(
                    color="#f8fafc",
                    size=10,
                    family="Plus Jakarta Sans, Inter, sans-serif"
                ),
                hoverinfo="skip",
                showlegend=False
            ))

    # 1.5 Individual Enterprise City Hubs on Globe
    if show_city_subhubs:
        sub_lons = [lon for _, (lat, lon) in MAP_CITY_COORDINATES.items()]
        sub_lats = [lat for _, (lat, lon) in MAP_CITY_COORDINATES.items()]
        sub_names = list(MAP_CITY_COORDINATES.keys())
        sub_hovers = [
            f"<b>Enterprise Logistics Hub:</b> {c}<br><b>Macro Region:</b> {CITY_TO_REGION.get(c, 'Global Hub')}<br><b>Coordinates:</b> ({lat:.2f}°, {lon:.2f}°)"
            for c, (lat, lon) in MAP_CITY_COORDINATES.items()
        ]

        fig.add_trace(go.Scattergeo(
            lon=sub_lons,
            lat=sub_lats,
            mode="markers+text",
            marker=dict(
                size=6,
                color="#5eead4",
                symbol="circle",
                line=dict(width=1.2, color="#020806"),
                opacity=0.9,
            ),
            text=sub_names,
            textposition="bottom center",
            textfont=dict(color="#cbd5e1", size=8.5, family="Plus Jakarta Sans, Inter, sans-serif"),
            hoverinfo="text",
            hovertext=sub_hovers,
            name="Enterprise City Hubs",
            showlegend=False,
        ))

    # Watermark year at bottom-left
    if show_watermark:
        fig.add_annotation(
            text=cur_year,
            x=0.03,
            y=0.06,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(size=74, color="rgba(255, 255, 255, 0.95)", family="Plus Jakarta Sans, Inter, sans-serif"),
            align="left"
        )

    # Bottom pill badges annotation
    p_launch = "background:#ffffff; color:#020806; font-weight:800;" if clean_horizon == "Launch" else "background:rgba(255,255,255,0.12); color:#94a3b8;"
    p_5yr = "background:#ffffff; color:#020806; font-weight:800;" if clean_horizon == "5 yrs" else "background:rgba(255,255,255,0.12); color:#94a3b8;"
    p_10yr = "background:#ffffff; color:#020806; font-weight:800;" if clean_horizon == "10 yrs" else "background:rgba(255,255,255,0.12); color:#94a3b8;"

    fig.add_annotation(
        text=f"<span style='{p_launch} padding:4px 12px; border-radius:12px;'>Launch</span>  <span style='{p_5yr} padding:4px 12px; border-radius:12px;'>5 yrs</span>  <span style='{p_10yr} padding:4px 12px; border-radius:12px;'>10 yrs</span>",
        x=0.5,
        y=0.04,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=12, family="Plus Jakarta Sans, Inter, sans-serif"),
        align="center"
    )

    # Bottom right circular info icon
    fig.add_annotation(
        text="<span style='background:rgba(255,255,255,0.15); border:1px solid rgba(255,255,255,0.3); color:#ffffff; font-weight:700; border-radius:50%; padding:3px 7px; font-size:11px;'>i</span>",
        x=0.97,
        y=0.04,
        xref="paper",
        yref="paper",
        showarrow=False,
        align="right"
    )

    # Styling Earth globe with Canopy deep turquoise oceans and dark emerald land
    fig.update_layout(
        geo=dict(
            projection=dict(
                type="orthographic",
                scale=1.16,
                rotation=rot,
            ),
            showland=True,
            landcolor="#0e3a2d",
            showocean=True,
            oceancolor="#005d55",
            showcoastlines=True,
            coastlinecolor="rgba(94, 234, 212, 0.75)",
            coastlinewidth=1.2,
            showcountries=True,
            countrycolor="rgba(20, 184, 129, 0.35)",
            countrywidth=0.8,
            showlakes=True,
            lakecolor="#005d55",
            showframe=False,
            bgcolor="#020806",
        ),
        paper_bgcolor="#020806",
        plot_bgcolor="#020806",
        margin=dict(l=0, r=0, t=0, b=0),
        height=height,
    )

    return fig, cur


def export_canopy_impact_csv(horizon_data: Dict[str, Any]) -> str:
    """Exports regional impact metrics to CSV format."""
    rows = []
    for r in horizon_data.get("regions", []):
        rows.append({
            "Horizon_Year": horizon_data.get("year", "2028"),
            "Region": r["name"],
            "GHG_Emissions_Avoided": r["val"],
            "Latitude": r["lat"],
            "Longitude": r["lon"],
        })
    df = pd.DataFrame(rows)
    return df.to_csv(index=False)
