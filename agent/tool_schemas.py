"""
Validated JSON Function Schemas for CarbonIQ Agent Tools
Member 2 Task - Structured Function Calling & Tool Declaration Schemas
Compliant with official Google GenAI SDK (google-genai) and OpenAI tool calling specifications.
"""

from typing import Any, Dict, List

# Standard JSON schema declarations for all 15 CarbonIQ agent tools
TOOLS_SCHEMA_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "forecast_emissions",
        "description": "Forecasts future greenhouse gas emissions across the supply chain using trained champion ML time-series models with confidence intervals.",
        "parameters": {
            "type": "object",
            "properties": {
                "periods": {
                    "type": "integer",
                    "description": "Number of future periods (e.g. weeks or months) to forecast ahead. Defaults to 4.",
                    "default": 4,
                },
                "granularity": {
                    "type": "string",
                    "enum": ["W-MON", "M"],
                    "description": "Time granularity: 'W-MON' for weekly or 'M' for monthly.",
                    "default": "W-MON",
                },
            },
            "required": [],
        },
    },
    {
        "name": "find_alternatives",
        "description": "Finds lower-emission alternative transport modes or greener supplier options for high-emission shipments, computing CO2 savings, cost delta in INR, and lead time impact.",
        "parameters": {
            "type": "object",
            "properties": {
                "shipment_id": {
                    "type": "string",
                    "description": "Specific shipment ID to evaluate alternatives for, e.g. 'SHP-0042'.",
                },
                "mode_filter": {
                    "type": "string",
                    "enum": ["Air", "Road", "Rail", "Sea", "All"],
                    "description": "Filter candidate shipments by transport mode (typically 'Air' for high-carbon modal shifts).",
                    "default": "Air",
                },
                "top_n": {
                    "type": "integer",
                    "description": "Maximum number of alternative recommendations to return.",
                    "default": 5,
                },
            },
            "required": [],
        },
    },
    {
        "name": "generate_report",
        "description": "Generates comprehensive executive carbon accounting summaries, Scope 3 hotspot breakdowns, top emitting suppliers, and transport mode distributions.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "query_shipments",
        "description": "Queries historical and active supply chain shipments from CARBON.SHIPMENTS with filtering by transport mode, completion status, or minimum emissions.",
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "description": "Filter by transport mode: 'Air', 'Road', 'Rail', or 'Sea'.",
                },
                "status": {
                    "type": "string",
                    "description": "Filter by data status: 'completed', 'in_transit', or 'all'.",
                },
                "min_emissions": {
                    "type": "number",
                    "description": "Minimum emission threshold in kg CO2e.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of shipment records to return.",
                    "default": 10,
                },
            },
            "required": [],
        },
    },
    {
        "name": "calculate_emissions",
        "description": "Calculates logistics carbon emissions (in kg CO2e) for a shipment given distance in km, cargo weight in tonnes, and transport mode using verified GHG Protocol emission factors.",
        "parameters": {
            "type": "object",
            "properties": {
                "distance_km": {
                    "type": "number",
                    "description": "Distance traveled in kilometers.",
                },
                "weight_tonnes": {
                    "type": "number",
                    "description": "Cargo payload weight in metric tonnes.",
                },
                "transport_mode": {
                    "type": "string",
                    "enum": ["Road", "Rail", "Sea", "Air"],
                    "description": "Freight transport mode.",
                },
            },
            "required": ["distance_km", "weight_tonnes", "transport_mode"],
        },
    },
    {
        "name": "predict_missing_emissions",
        "description": "Predicts and gap-fills missing logistics fields (corridor distance or payload weight) and estimates carbon emissions using Random Forest corridor regressors.",
        "parameters": {
            "type": "object",
            "properties": {
                "shipment_id": {
                    "type": "string",
                    "description": "Shipment ID containing missing distance, weight, or fuel litres.",
                },
            },
            "required": ["shipment_id"],
        },
    },
    {
        "name": "dynamic_sql_query",
        "description": "Executes a safe, read-only SQL query against CARBON schema tables (CARBON.SHIPMENTS, CARBON.SUPPLIERS, CARBON.EMISSION_RESULTS, CARBON.FORECASTS, CARBON.GOALS, CARBON.RECOMMENDATIONS).",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Read-only SELECT SQL statement.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_sourcing_recommendations",
        "description": "Evaluates material-level supplier sourcing and domestic nearshoring alternatives from CARBON.ALTERNATIVES comparing overseas vs domestic vendors.",
        "parameters": {
            "type": "object",
            "properties": {
                "target_reduction_pct": {
                    "type": "number",
                    "description": "Target carbon reduction percentage (e.g. 15.0 for 15%).",
                    "default": 15.0,
                },
            },
            "required": [],
        },
    },
    {
        "name": "simulate_budget",
        "description": "Runs a carbon budget knapsack optimization simulator to achieve a specific carbon reduction target while optimizing logistics cost in INR.",
        "parameters": {
            "type": "object",
            "properties": {
                "target_reduction_pct": {
                    "type": "number",
                    "description": "Desired Scope 3 reduction percentage (e.g. 20.0).",
                    "default": 20.0,
                },
            },
            "required": [],
        },
    },
    {
        "name": "detect_anomalies",
        "description": "Detects statistical carbon emission anomalies and corridor intensity outliers using Scikit-Learn Isolation Forest and Z-score tests.",
        "parameters": {
            "type": "object",
            "properties": {
                "threshold_z": {
                    "type": "number",
                    "description": "Z-score threshold for anomaly flag (defaults to 2.5).",
                    "default": 2.5,
                },
            },
            "required": [],
        },
    },
    {
        "name": "simulate_what_if",
        "description": "Simulates What-If scenario interventions including facility clean grid adoption %, transport modal shift %, and supplier ESG tier preference %.",
        "parameters": {
            "type": "object",
            "properties": {
                "clean_grid_pct": {
                    "type": "number",
                    "description": "Percentage of clean renewable electricity powering warehousing/manufacturing (0-100).",
                    "default": 0.0,
                },
                "modal_shift_pct": {
                    "type": "number",
                    "description": "Percentage of high-carbon air freight shifted to rail/road (0-100).",
                    "default": 25.0,
                },
                "supplier_shift_pct": {
                    "type": "number",
                    "description": "Percentage of procurement volume shifted to Tier A sustainable suppliers (0-100).",
                    "default": 20.0,
                },
            },
            "required": [],
        },
    },
    {
        "name": "get_supplier_scorecards_tool",
        "description": "Retrieves sustainability scorecards, ESG tier classifications (Class A/B/C), and decarbonization ratings for supply chain vendors.",
        "parameters": {
            "type": "object",
            "properties": {
                "supplier_id": {
                    "type": "string",
                    "description": "Optional specific supplier ID (e.g. 'SUP001', 'SUP002') or omit for all suppliers.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "get_goals_status",
        "description": "Retrieves progress against corporate ESG decarbonization goals, glidepath targets, and current attainment status.",
        "parameters": {
            "type": "object",
            "properties": {
                "goal_id": {
                    "type": "string",
                    "description": "Optional specific goal ID, e.g. 'GOAL-001'.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "analyze_root_cause_tool",
        "description": "Performs diagnostic root-cause analysis on carbon emission spikes, isolating driver factors (freight payload surge, corridor distance, or inefficient mode).",
        "parameters": {
            "type": "object",
            "properties": {
                "driver": {
                    "type": "string",
                    "description": "Specific driver or transport corridor to isolate.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "get_recommendations_tool",
        "description": "Fetches prioritized decarbonization initiatives from the active AI decarbonization recommendations register.",
        "parameters": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "description": "Filter by status: 'Active', 'Under Review', 'Approved', 'Implemented'.",
                },
                "category": {
                    "type": "string",
                    "description": "Filter by operational category: 'Modal Shift', 'Supplier Decarbonization', 'Consolidation', 'Clean Grid'.",
                },
            },
            "required": [],
        },
    },
]


def get_openai_tools() -> List[Dict[str, Any]]:
    """Returns tool declarations formatted for OpenAI function calling."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            },
        }
        for t in TOOLS_SCHEMA_DEFINITIONS
    ]


def get_gemini_tools() -> List[Any]:
    """
    Returns tool declarations formatted for the official Google GenAI SDK (google-genai).
    """
    try:
        from google.genai import types

        function_declarations = []
        for t in TOOLS_SCHEMA_DEFINITIONS:
            # Convert JSON schema properties to GenAI types
            decl = types.FunctionDeclaration(
                name=t["name"],
                description=t["description"],
                parameters=t["parameters"],
            )
            function_declarations.append(decl)

        return [types.Tool(function_declarations=function_declarations)]
    except Exception:
        # Fallback dictionary declarations if types module is unavailable
        return TOOLS_SCHEMA_DEFINITIONS
