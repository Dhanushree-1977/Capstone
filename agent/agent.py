"""
Agent Core and Routing Assistant
Member 2 Task - Agent Core, Intent Routing, Tool Execution, and Chat Logging
"""

import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple
from dotenv import load_dotenv

from agent import agent_tools
from src.query_functions import log_chat_interaction, update_chat_feedback

load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-1.5-flash")


class CarbonAgent:
    """
    Intelligent Agent for Supply-Chain Carbon Footprint Management.
    Understands questions, selects the appropriate tool, and explains trade-offs.
    """

    def __init__(self):
        self.tools = {
            "forecast_emissions": agent_tools.forecast_emissions,
            "find_alternatives": agent_tools.find_alternatives,
            "generate_report": agent_tools.generate_report,
            "query_shipments": agent_tools.query_shipments,
            "calculate_emissions": agent_tools.calculate_emissions,
            "predict_missing_emissions": agent_tools.predict_missing_emissions,
        }

    def route_intent(self, question: str) -> Tuple[str, Dict[str, Any]]:
        """
        Routes the user question to the most appropriate tool and extracts arguments.
        """
        q = question.lower().strip()

        # 1. Forecasting questions
        if any(re.search(rf"\b{re.escape(w)}\b", q) for w in ["forecast", "future", "predict next", "projection", "next quarter", "trend", "trajectory", "q3", "q4"]):
            months = 3
            if "6 month" in q or "six month" in q:
                months = 6
            elif "month" in q and re.search(r"(\d+)\s*month", q):
                match = re.search(r"(\d+)\s*month", q)
                if match:
                    months = min(12, int(match.group(1)))
            return "forecast_emissions", {"period_months": months}

        # 2. Executive Report / Summary / Overview / Hotspots (checked early if explicit summary keyword)
        if any(re.search(rf"\b{re.escape(w)}\b", q) for w in ["report", "overview", "summary", "summarize", "total emission", "total emissions", "hotspot", "hotspots", "high last quarter"]):
            return "generate_report", {}

        # 3. Calculation requests (e.g., "Calculate emissions for 5 tonnes 1200 km road", "Compute carbon footprint for 5 tonnes...")
        if any(re.search(rf"\b{re.escape(w)}\b", q) for w in ["calculate", "formula", "compute"]) or (("tonne" in q or "ton" in q) and ("km" in q or "kilometer" in q)):
            wt_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:tonne|ton|t|kg)", q)
            dist_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:km|kilometer)", q)
            mode = "Road"
            for m in ["air", "sea", "rail", "road"]:
                if m in q:
                    mode = m.capitalize()
                    break

            weight = float(wt_match.group(1)) if wt_match else 5.0
            distance = float(dist_match.group(1)) if dist_match else 1000.0
            return "calculate_emissions", {"weight_tonnes": weight, "distance_km": distance, "transport_mode": mode}

        # 3. Recommendations & Alternative options (trade-offs)
        if any(re.search(rf"\b{re.escape(w)}\b", q) for w in ["alternative", "alternatives", "recommend", "recommendations", "reduce", "lower", "trade-off", "trade-offs", "switch", "saving", "air to", "modal shift", "cut"]):
            mode = "Air"
            if "road" in q and "rail" in q:
                mode = "Road"
            elif "sea" in q:
                mode = "Sea"
            return "find_alternatives", {"transport_mode": mode}

        # 4. Missing data estimation
        if any(re.search(rf"\b{re.escape(w)}\b", q) for w in ["missing", "incomplete", "estimate gap", "no distance", "blank"]):
            return "predict_missing_emissions", {
                "shipment_data": {"SHIPMENT_ID": "INCOMPLETE_SAMPLE", "TRANSPORT_MODE": "Road", "WEIGHT_TONNES": 8.0}
            }

        # 5. Query shipments / suppliers
        if any(re.search(rf"\b{re.escape(w)}\b", q) for w in ["shipment", "shipments", "supplier", "suppliers", "show", "list", "filter", "how many", "query", "record", "records"]):
            mode = None
            for m in ["air", "sea", "rail", "road"]:
                if m in q:
                    mode = m.capitalize()
                    break
            return "query_shipments", {"transport_mode": mode, "limit": 5}

        # 6. Executive Report / Summary / Overview / Hotspots
        if any(re.search(rf"\b{re.escape(w)}\b", q) for w in ["report", "overview", "summary", "summarize", "total emission", "total emissions", "hotspot", "hotspots", "high last quarter", "footprint"]):
            return "generate_report", {}

        # Default fallback to report
        return "generate_report", {}

    def execute_query(self, question: str) -> Dict[str, Any]:
        """
        Executes a question through routing, tool invocation, synthesis, and logs to CHAT_LOGS.
        """
        start_time = time.time()
        tool_name, tool_kwargs = self.route_intent(question)
        tool_fn = self.tools.get(tool_name, agent_tools.generate_report)

        # Execute tool
        tool_result = tool_fn(**tool_kwargs)

        # Synthesize plain-language explanation
        explanation = self._synthesize_response(question, tool_name, tool_result)

        elapsed_ms = int((time.time() - start_time) * 1000)

        # Log to CARBON.CHAT_LOGS
        log_id = log_chat_interaction(
            question=question,
            tool_used=tool_name,
            answer=explanation,
            response_ms=elapsed_ms,
            feedback=None,
        )

        return {
            "log_id": log_id,
            "question": question,
            "tool_used": tool_name,
            "tool_output": tool_result,
            "answer": explanation,
            "response_ms": elapsed_ms,
        }

    def _synthesize_response(self, question: str, tool_name: str, tool_output: Dict[str, Any]) -> str:
        """
        Synthesizes a clear, explainable business answer explaining the reasoning and trade-offs.
        """
        if tool_name == "find_alternatives":
            recs = tool_output.get("details", [])
            summary = tool_output.get("portfolio_summary", {})
            text = (
                f"### Carbon Reduction Recommendation\n\n"
                f"Based on your logistics profile, air freight produces a disproportionate share of Scope 3 emissions. "
                f"Here are key trade-off recommendations:\n\n"
            )
            for i, r in enumerate(recs[:3], 1):
                cost_delta = r.get("cost_delta_inr", 0)
                if cost_delta < 0:
                    cost_info = f"Saves INR {abs(cost_delta):,.0f}"
                else:
                    cost_info = f"+INR {cost_delta:,.0f} extra cost"

                text += (
                    f"**Option {i}: Shipment {r['shipment_id']} ({r['origin']} -> {r['destination']})**\n"
                    f"- **Shift:** Move from **{r['current_mode']}** to **{r['recommended_mode']}**\n"
                    f"- **CO2 Savings:** **{r['co2_saved_kg']:,.1f} kg CO2e** ({r['reduction_pct']}% reduction)\n"
                    f"- **Cost Trade-off:** {cost_info}\n"
                    f"- **Lead Time Trade-off:** +{r['lead_time_delta_days']} days extra transit time (Feasibility: {r['feasibility']})\n\n"
                )
            text += (
                f"> **Strategic Summary:** Adopting modal shifts across candidate air shipments can reduce "
                f"**{summary.get('total_co2_saved_tonnes', 0)} tonnes CO2e** with minimal operational delay."
            )
            return text

        elif tool_name == "forecast_emissions":
            return (
                f"### Emissions Forecast\n\n"
                f"{tool_output.get('summary', '')}\n\n"
                f"Our time-series model accounts for seasonal shipment volume. Projections are logged in "
                f"`CARBON.FORECASTS` with 90% confidence bands to guide supplier quota allocation."
            )

        elif tool_name == "generate_report":
            return (
                f"### Supply-Chain Carbon Footprint Executive Report\n\n"
                f"- **Total Recorded Footprint:** **{tool_output.get('total_emissions_tonnes', 0)} tonnes CO2e**\n"
                f"- **Primary Carbon Hotspot:** Air freight accounts for **{tool_output.get('air_freight_emissions_share', '0%')}** of total transport emissions.\n"
                f"- **Reduction Potential:** Feasible supplier & mode optimization can cut **{tool_output.get('reduction_potential_tonnes', 0)} tonnes CO2e** ({tool_output.get('reduction_potential_pct', '0%')}).\n"
                f"- **Upcoming Quarter Forecast:** Expected baseline is **{tool_output.get('next_quarter_forecast_tonnes', 0)} tonnes CO2e**."
            )

        elif tool_name == "calculate_emissions":
            return (
                f"### Factor-Based Emission Calculation\n\n"
                f"{tool_output.get('summary', '')}\n\n"
                f"Formula used: `Distance (km) x Weight (tonnes) x Emission Factor ({tool_output.get('emission_factor_kg_tonne_km')} kg/t-km)`."
            )

        elif tool_name == "predict_missing_emissions":
            return (
                f"### Missing Data Gap-Filling (ML Estimate)\n\n"
                f"{tool_output.get('summary', '')}\n\n"
                f"Estimated via Random Forest gap-filling model trained on historical shipment attributes, avoiding bias from average-fill."
            )

        else:
            return tool_output.get("summary", "Query executed successfully.")


agent_instance = CarbonAgent()


def ask_agent(question: str) -> Dict[str, Any]:
    return agent_instance.execute_query(question)


if __name__ == "__main__":
    print("Testing Carbon Agent...")
    res = ask_agent("How can we reduce our emissions from air freight?")
    print(res["answer"])
    print(f"\nTool Used: {res['tool_used']} (Latency: {res['response_ms']} ms)")
