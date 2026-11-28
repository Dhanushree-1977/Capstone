"""
Intent Recognizer and Entity Extraction Module
Understands the user's actual question, identifies intent categories, extracts entities,
detects greetings vs substantive questions, handles follow-ups, and screens out-of-scope topics.
"""

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class IntentType(str, Enum):
    GREETING = "greeting"
    EMISSIONS = "emissions"
    SHIPMENTS = "shipments"
    SUPPLIERS = "suppliers"
    TRANSPORT = "transport"
    FORECASTING = "forecasting"
    OPTIMIZATION = "optimization"
    ESG_REPORTS = "esg_reports"
    CALCULATION = "calculation"
    GAP_FILLING = "gap_filling"
    FOLLOW_UP = "follow_up"
    OUT_OF_SCOPE = "out_of_scope"


@dataclass
class IntentResult:
    intent: IntentType
    target_tool: str
    tool_kwargs: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    entities: Dict[str, Any] = field(default_factory=dict)
    has_greeting: bool = False
    is_pure_greeting: bool = False
    greeting_subtype: Optional[str] = None
    is_follow_up: bool = False
    follow_up_type: Optional[str] = None
    clean_question: str = ""


class IntentRecognizer:
    """
    Intelligent context-aware intent recognizer for CarbonIQ.
    Differentiates between greetings, domain questions, follow-ups, and out-of-scope inquiries.
    """

    GREETING_PATTERNS = {
        "morning": [
            r"\b(?:good\s+morning|morning)\b",
        ],
        "afternoon": [
            r"\b(?:good\s+afternoon|afternoon)\b",
        ],
        "evening": [
            r"\b(?:good\s+evening|evening|good\s+day)\b",
        ],
        "how_are_you": [
            r"\b(?:how\s+are\s+you|how\s+are\s+you\s+doing|how\s+r\s+u|how\s+do\s+you\s+do|how\'s\s+it\s+going|hows\s+it\s+going)\b",
        ],
        "thank_you": [
            r"\b(?:thank\s+you|thanks|thanks\s+a\s+lot|thank\s+you\s+so\s+much|thank\s+u|thx|appreciate\s+it)\b",
        ],
        "bye": [
            r"\b(?:bye|goodbye|bye\s+bye|see\s+you|see\s+ya|cya|farewell|have\s+a\s+good\s+day|have\s+a\s+nice\s+day)\b",
        ],
        "hello": [
            r"\b(?:hi|hii|hiii|hello|hey|heyy|greetings|howdy|sup|yo|namaste|hola|hiya)\b",
        ],
    }

    OUT_OF_SCOPE_PATTERNS = [
        r"\b(?:recipe|cook|bake|pasta|pizza|cake|salad|dinner|lunch|breakfast)\b",
        r"\b(?:weather|temperature|forecast for (?:paris|london|new york|tokyo|delhi|mumbai))\b",
        r"\b(?:football|cricket|nba|world cup|super bowl|messi|ronaldo|ipl)\b",
        r"\b(?:movie|cinema|actor|actress|hollywood|bollywood|netflix|song)\b",
        r"\b(?:poem|story|joke|riddle|song lyrics|write a poem)\b",
        r"\b(?:write python code for|javascript|html code|quicksort|binary search|leetcode)\b",
        r"\b(?:capital of|president of|prime minister of|who is the king)\b",
        r"\b(?:medical advice|symptom|headache|fever|prescription)\b",
    ]

    DOMAIN_KEYWORDS = [
        "emission", "emissions", "carbon", "co2", "footprint", "scope 1", "scope 2", "scope 3",
        "shipment", "shipments", "supplier", "suppliers", "transport", "freight",
        "air", "sea", "road", "rail", "maritime", "logistics", "tonne", "tonnes",
        "ton", "tons", "km", "kilometer", "distance", "weight", "forecast",
        "projection", "trend", "reduction", "reduce", "alternative", "alternatives",
        "trade-off", "trade-offs", "saving", "modal shift", "esg", "sustainability",
        "hotspot", "hotspots", "factor", "gap", "missing", "route", "routes", "cargo",
        "vendor", "vendors", "ghg", "greenhouse", "consolidation"
    ]

    def recognize(
        self,
        question: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> IntentResult:
        """
        Analyzes the user's question, extracts entities, and maps to the appropriate tool.
        """
        raw_q = question.strip()
        q = raw_q.lower()
        cleaned_no_punct = re.sub(r"[^\w\s]", " ", q).strip()
        tokens = cleaned_no_punct.split()

        entities = self._extract_entities(raw_q, q)

        # -------------------------------------------------------------
        # 1. Greeting Detection (Pure vs Mixed)
        # -------------------------------------------------------------
        has_greeting, greeting_subtype = self._detect_greeting(q, cleaned_no_punct)

        has_domain_keywords = any(kw in q for kw in self.DOMAIN_KEYWORDS)
        has_calc_numbers = bool(re.search(r"\d+\s*(?:tonne|ton|km|kg)", q))

        # Pure greeting check: Contains greeting and lacks any domain keywords or calculations
        if has_greeting and not has_domain_keywords and not has_calc_numbers:
            return IntentResult(
                intent=IntentType.GREETING,
                target_tool="system_greeting",
                tool_kwargs={},
                has_greeting=True,
                is_pure_greeting=True,
                greeting_subtype=greeting_subtype,
                clean_question=raw_q,
                entities=entities,
            )

        # -------------------------------------------------------------
        # 2. Context Follow-Up Detection (e.g., "why?", "explain more", "what about road transport?")
        # -------------------------------------------------------------
        if context and self._is_follow_up_phrase(q):
            follow_type, target_tool, tool_kwargs = self._resolve_follow_up(q, context, entities)
            return IntentResult(
                intent=IntentType.FOLLOW_UP,
                target_tool=target_tool,
                tool_kwargs=tool_kwargs,
                has_greeting=has_greeting,
                is_pure_greeting=False,
                greeting_subtype=greeting_subtype,
                is_follow_up=True,
                follow_up_type=follow_type,
                clean_question=raw_q,
                entities=entities,
            )

        # -------------------------------------------------------------
        # 3. Out-of-Scope Screening
        # -------------------------------------------------------------
        if not has_domain_keywords and not has_calc_numbers:
            for pattern in self.OUT_OF_SCOPE_PATTERNS:
                if re.search(pattern, q):
                    return IntentResult(
                        intent=IntentType.OUT_OF_SCOPE,
                        target_tool="out_of_scope",
                        tool_kwargs={"query": raw_q},
                        has_greeting=has_greeting,
                        is_pure_greeting=False,
                        greeting_subtype=greeting_subtype,
                        clean_question=raw_q,
                        entities=entities,
                    )

        # -------------------------------------------------------------
        # 3b. Advanced SQL & Sourcing Intelligence
        # -------------------------------------------------------------
        # Safe Dynamic SQL queries (e.g. SELECT * FROM CARBON.SHIPMENTS ...)
        if q.startswith("select ") and any(t in q for t in ["shipments", "suppliers", "emission_results", "alternatives", "forecasts"]):
            return IntentResult(
                intent=IntentType.SHIPMENTS,
                target_tool="dynamic_sql_query",
                tool_kwargs={"sql_query": raw_q},
                has_greeting=has_greeting,
                greeting_subtype=greeting_subtype,
                clean_question=raw_q,
                entities=entities,
            )

        # Carbon budget simulation queries (e.g. "simulate a 20% carbon reduction budget")
        if "budget" in q and any(w in q for w in ["simulate", "simulation", "target", "scenario"]):
            target_pct = 20.0
            pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%", q)
            if pct_match:
                target_pct = float(pct_match.group(1))
            return IntentResult(
                intent=IntentType.OPTIMIZATION,
                target_tool="simulate_budget",
                tool_kwargs={"target_reduction_pct": target_pct},
                has_greeting=has_greeting,
                greeting_subtype=greeting_subtype,
                clean_question=raw_q,
                entities=entities,
            )

        # Material-level sourcing and domestic nearshoring queries
        if (
            any(w in q for w in ["nearshore", "nearshoring", "sourcing alternative", "sourcing options", "sustainable sourcing"])
            or (any(m in q for m in ["dye", "cotton", "trims", "packaging", "fabrics", "hardware", "chemicals", "auto components"]) and any(w in q for w in ["alternative", "alternatives", "supplier", "suppliers", "nearshore"]))
        ):
            mat = None
            for m in ["dye", "cotton", "trims", "packaging", "fabrics", "hardware", "chemicals", "auto components"]:
                if m in q:
                    mat = m.title()
                    break
            return IntentResult(
                intent=IntentType.OPTIMIZATION,
                target_tool="get_sourcing_recommendations",
                tool_kwargs={"material": mat, "supplier_id": entities.get("supplier_id")},
                has_greeting=has_greeting,
                greeting_subtype=greeting_subtype,
                clean_question=raw_q,
                entities=entities,
            )

        # 3c. Advanced Sustainability Intelligence Tools

        # Anomaly Detection queries
        if any(w in q for w in ["anomaly", "anomalies", "outlier", "outliers", "unusual emission", "emission spike", "emission spikes"]):
            mode = entities.get("mode")
            severity = None
            for s in ["critical", "high", "medium", "low"]:
                if s in q:
                    severity = s.capitalize()
                    break
            return IntentResult(
                intent=IntentType.EMISSIONS,
                target_tool="detect_anomalies",
                tool_kwargs={"mode_filter": mode, "min_severity": severity, "top_n": 5},
                has_greeting=has_greeting,
                greeting_subtype=greeting_subtype,
                clean_question=raw_q,
                entities=entities,
            )

        # What-If Simulation queries
        if "what if" in q or "what-if" in q:
            modes_found = []
            for m in ["air", "road", "rail", "sea"]:
                if m in q:
                    modes_found.append(m.capitalize())
            current_mode = modes_found[0] if modes_found else "Air"
            simulated_mode = modes_found[1] if len(modes_found) > 1 else ("Rail" if current_mode != "Rail" else "Road")

            wt_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:tonne|ton|t|kg)", q)
            dist_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:km|kilometer)", q)
            weight = float(wt_match.group(1)) if wt_match else 10.0
            distance = float(dist_match.group(1)) if dist_match else 2500.0

            return IntentResult(
                intent=IntentType.OPTIMIZATION,
                target_tool="simulate_what_if",
                tool_kwargs={
                    "current_mode": current_mode,
                    "simulated_mode": simulated_mode,
                    "weight_tonnes": weight,
                    "distance_km": distance,
                },
                has_greeting=has_greeting,
                greeting_subtype=greeting_subtype,
                clean_question=raw_q,
                entities=entities,
            )

        # Root Cause Analysis queries
        if any(w in q for w in ["root cause", "waterfall", "decompose", "decomposition", "attribution", "driver analysis"]):
            return IntentResult(
                intent=IntentType.EMISSIONS,
                target_tool="analyze_root_cause_tool",
                tool_kwargs={"period_type": "quarter"},
                has_greeting=has_greeting,
                greeting_subtype=greeting_subtype,
                clean_question=raw_q,
                entities=entities,
            )

        # Supplier Sustainability Scorecards queries
        if any(w in q for w in ["scorecard", "scorecards", "sustainability score", "compare supplier", "compare suppliers"]):
            return IntentResult(
                intent=IntentType.SUPPLIERS,
                target_tool="get_supplier_scorecards_tool",
                tool_kwargs={"supplier_id": entities.get("supplier_id")},
                has_greeting=has_greeting,
                greeting_subtype=greeting_subtype,
                clean_question=raw_q,
                entities=entities,
            )

        # Goals and Carbon Reduction Target Tracking
        if "goal" in q or "glidepath" in q or ("target" in q and any(w in q for w in ["progress", "status", "track", "meet", "achieved", "on track"])):
            return IntentResult(
                intent=IntentType.EMISSIONS,
                target_tool="get_goals_status",
                tool_kwargs={},
                has_greeting=has_greeting,
                greeting_subtype=greeting_subtype,
                clean_question=raw_q,
                entities=entities,
            )

        # -------------------------------------------------------------
        # 4. Standard Domain Routing (Strictly preserves 50 benchmark cases)
        # -------------------------------------------------------------

        # A. Forecasting
        if any(re.search(rf"\b{re.escape(w)}\b", q) for w in [
            "forecast", "future", "predict next", "projection", "next quarter",
            "trend", "trajectory", "q3", "q4", "predict next month", "next month's",
            "next-month", "future emissions"
        ]):
            months = 3
            if "6 month" in q or "six month" in q:
                months = 6
            elif "month" in q and re.search(r"(\d+)\s*month", q):
                match = re.search(r"(\d+)\s*month", q)
                if match:
                    months = min(12, int(match.group(1)))
            entities["period_months"] = months
            return IntentResult(
                intent=IntentType.FORECASTING,
                target_tool="forecast_emissions",
                tool_kwargs={"period_months": months},
                has_greeting=has_greeting,
                greeting_subtype=greeting_subtype,
                clean_question=raw_q,
                entities=entities,
            )

        # B. Calculation requests
        if any(re.search(rf"\b{re.escape(w)}\b", q) for w in ["calculate", "formula", "compute"]) or (
            ("tonne" in q or "ton" in q) and ("km" in q or "kilometer" in q)
        ):
            wt_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:tonne|ton|t|kg)", q)
            dist_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:km|kilometer)", q)
            mode = "Road"
            for m in ["air", "sea", "rail", "road"]:
                if m in q:
                    mode = m.capitalize()
                    break

            weight = float(wt_match.group(1)) if wt_match else 5.0
            distance = float(dist_match.group(1)) if dist_match else 1000.0
            entities.update({"weight_tonnes": weight, "distance_km": distance, "mode": mode})

            return IntentResult(
                intent=IntentType.CALCULATION,
                target_tool="calculate_emissions",
                tool_kwargs={"weight_tonnes": weight, "distance_km": distance, "transport_mode": mode},
                has_greeting=has_greeting,
                greeting_subtype=greeting_subtype,
                clean_question=raw_q,
                entities=entities,
            )

        # C. Alternatives, Optimization & Trade-Offs
        if any(re.search(rf"\b{re.escape(w)}\b", q) for w in [
            "alternative", "alternatives", "recommend", "recommendations",
            "reduce", "lower", "trade-off", "trade-offs", "switch", "saving",
            "air to", "modal shift", "cut", "optimize transportation", "carbon reduction",
            "reduce emissions", "reduce carbon footprint", "improve sustainability",
            "sustainable recommendations", "decarbonization", "consolidation"
        ]):
            mode = "Air"
            if "road" in q and "rail" in q:
                mode = "Road"
            elif "sea" in q:
                mode = "Sea"
            elif "road" in q:
                mode = "Road"
            elif "rail" in q:
                mode = "Rail"
            entities["mode"] = mode

            return IntentResult(
                intent=IntentType.OPTIMIZATION,
                target_tool="find_alternatives",
                tool_kwargs={"transport_mode": mode},
                has_greeting=has_greeting,
                greeting_subtype=greeting_subtype,
                clean_question=raw_q,
                entities=entities,
            )

        # D. Missing data estimation
        if any(re.search(rf"\b{re.escape(w)}\b", q) for w in [
            "missing", "incomplete", "estimate gap", "no distance", "blank", "gap-fill"
        ]):
            return IntentResult(
                intent=IntentType.GAP_FILLING,
                target_tool="predict_missing_emissions",
                tool_kwargs={
                    "shipment_data": {"SHIPMENT_ID": "INCOMPLETE_SAMPLE", "TRANSPORT_MODE": "Road", "WEIGHT_TONNES": 8.0}
                },
                has_greeting=has_greeting,
                greeting_subtype=greeting_subtype,
                clean_question=raw_q,
                entities=entities,
            )

        # E. Specific Shipment or Shipments Inventory Query
        if entities.get("shipment_id"):
            return IntentResult(
                intent=IntentType.SHIPMENTS,
                target_tool="query_shipments",
                tool_kwargs={"shipment_id": entities["shipment_id"], "limit": 1},
                has_greeting=has_greeting,
                greeting_subtype=greeting_subtype,
                clean_question=raw_q,
                entities=entities,
            )

        if "route comparison" in q or "delivery routes" in q or "compare routes" in q or "compare delivery routes" in q:
            return IntentResult(
                intent=IntentType.SHIPMENTS,
                target_tool="query_shipments",
                tool_kwargs={"route_comparison": True, "limit": 5},
                has_greeting=has_greeting,
                greeting_subtype=greeting_subtype,
                clean_question=raw_q,
                entities=entities,
            )

        if any(re.search(rf"\b{re.escape(w)}\b", q) for w in [
            "shipment", "shipments", "show", "list", "filter", "how many",
            "query", "record", "records"
        ]) and not ("report" in q or "highest" in q or "hotspot" in q):
            mode = entities.get("mode")
            supplier_id = entities.get("supplier_id")
            return IntentResult(
                intent=IntentType.SHIPMENTS,
                target_tool="query_shipments",
                tool_kwargs={"supplier_id": supplier_id, "transport_mode": mode, "limit": 5},
                has_greeting=has_greeting,
                greeting_subtype=greeting_subtype,
                clean_question=raw_q,
                entities=entities,
            )

        # F. Executive Reports, Emissions Overview, Hotspots, Suppliers & Modes
        matched_intent = IntentType.ESG_REPORTS
        if "supplier" in q or "vendor" in q or "vendors" in q or "sourcing" in q:
            matched_intent = IntentType.SUPPLIERS
        elif "mode" in q or "transportation" in q or any(m.lower() in q for m in ["air", "road", "rail", "sea"]):
            matched_intent = IntentType.TRANSPORT
        elif "scope 1" in q or "scope 2" in q or "scope 3" in q or "greenhouse" in q or "ghg" in q or "emission" in q or "footprint" in q:
            matched_intent = IntentType.EMISSIONS

        return IntentResult(
            intent=matched_intent,
            target_tool="generate_report",
            tool_kwargs={},
            has_greeting=has_greeting,
            greeting_subtype=greeting_subtype,
            clean_question=raw_q,
            entities=entities,
        )

    def _detect_greeting(self, q: str, cleaned: str) -> Tuple[bool, Optional[str]]:
        """Identifies greeting presence and specific conversational greeting subtype."""
        for subtype, patterns in self.GREETING_PATTERNS.items():
            for pat in patterns:
                if re.search(pat, q, re.IGNORECASE) or re.search(pat, cleaned, re.IGNORECASE):
                    return True, subtype
        return False, None

    def _extract_entities(self, raw_q: str, q: str) -> Dict[str, Any]:
        """Extracts recognizable entities from the user's query."""
        entities: Dict[str, Any] = {}

        # 1. Transport Mode
        for mode in ["Air", "Road", "Rail", "Sea"]:
            if re.search(rf"\b{mode.lower()}\b", q):
                entities["mode"] = mode
                break

        # 2. Shipment ID (e.g., SHP0077, SHP-0123)
        shp_match = re.search(r"\b(shp[-\s]?\d{3,4})\b", q, re.IGNORECASE)
        if shp_match:
            clean_id = re.sub(r"[-\s]", "", shp_match.group(1)).upper()
            entities["shipment_id"] = clean_id

        # 3. Supplier ID (e.g., SUP001 to SUP008)
        sup_match = re.search(r"\b(sup[-\s]?\d{3})\b", q, re.IGNORECASE)
        if sup_match:
            clean_sup = re.sub(r"[-\s]", "", sup_match.group(1)).upper()
            entities["supplier_id"] = clean_sup

        # 4. Known Supplier Names
        supplier_names = {
            "green valley": "SUP001",
            "pacific trade": "SUP002",
            "euro goods": "SUP003",
            "global parts": "SUP004",
            "southern logistics": "SUP005",
            "nile industrial": "SUP006",
            "sakura components": "SUP007",
            "andes materials": "SUP008",
        }
        for name, sid in supplier_names.items():
            if name in q:
                entities["supplier_name"] = name.title()
                entities["supplier_id"] = sid
                break

        return entities

    def _is_follow_up_phrase(self, q: str) -> bool:
        """Determines if a query is a brief follow-up relying on conversation context."""
        cleaned = re.sub(r"[^\w\s]", "", q).strip()
        words = cleaned.split()

        # Follow-up "why"
        if cleaned in {
            "why", "why?", "why is that", "why is that?", "why so high",
            "why is it high", "what caused it", "what caused this", "why did this happen",
            "why are emissions high", "why are emissions so high"
        }:
            return True

        # Follow-up "explain more"
        if cleaned in {
            "explain more", "explain", "tell me more", "can you explain more",
            "more details", "elaborate", "expand on this", "go deeper", "more info"
        }:
            return True

        # Follow-up mode switches (e.g. "what about road transport?", "what about rail?")
        if cleaned.startswith("what about") or cleaned.startswith("how about") or "what about" in q or "how about" in q:
            return True

        # Follow-up "how to fix / reduce / what can we do" (requires demonstrative/pronoun or short phrase <= 5 words)
        has_demonstrative = any(w in words for w in ["it", "that", "this", "these"])
        if has_demonstrative or len(words) <= 5:
            if any(phrase in q for phrase in [
                "what can we do to reduce", "what can be done to reduce",
                "what can we do", "how can we reduce", "what are the alternatives",
                "how to fix", "how can we fix", "how to reduce", "what steps can we take",
                "how to lower", "what can be done"
            ]):
                return True

        if len(words) <= 5 and any(w in words for w in ["that", "this", "it"]):
            if any(w in words for w in ["fix", "reduce", "lower", "cut", "do"]):
                return True

        # Follow-up "show shipments" / "which shipments" (only if brief contextual query)
        if len(words) <= 4 and any(phrase in q for phrase in [
            "which shipments", "show shipments", "show those shipments",
            "show me the shipments", "list them", "show records"
        ]):
            return True

        # Follow-up pronoun questions (e.g. "How much would we save if we switched them to rail?")
        if any(w in words for w in ["them", "they", "those"]) and any(w in words for w in ["switch", "rail", "road", "sea", "air", "save", "cut", "shifted"]):
            return True

        return False

    def _resolve_follow_up(
        self,
        q: str,
        context: Dict[str, Any],
        entities: Dict[str, Any],
    ) -> Tuple[str, str, Dict[str, Any]]:
        """Resolves follow-up query against previous conversation context."""
        cleaned = re.sub(r"[^\w\s]", "", q).strip()
        active_mode = context.get("active_mode")
        active_supplier = context.get("active_supplier_name")
        active_supplier_id = context.get("active_supplier_id")
        last_tool = context.get("last_tool", "generate_report")

        # 1. Mode switch (e.g., "what about road transport?")
        if "what about" in q or "how about" in q:
            new_mode = entities.get("mode") or "Road"
            return "mode_switch", "generate_report", {"mode": new_mode}

        # 2. "Why?"
        if any(w in cleaned for w in ["why", "what caused"]):
            return "why", "generate_report", {"root_cause": True, "active_mode": active_mode, "active_supplier": active_supplier}

        # 3. "How to fix / reduce / what can we do?"
        if any(w in cleaned for w in ["fix", "reduce", "lower", "cut", "alternatives", "do", "steps"]):
            target_mode = active_mode or "Air"
            return "how_to_fix", "find_alternatives", {"transport_mode": target_mode}

        # 3b. Pronoun switch follow-up (e.g. "How much would we save if we switched them to rail?")
        if any(w in cleaned.split() for w in ["them", "they", "those"]) and any(w in cleaned.split() for w in ["switch", "rail", "road", "sea", "air", "shifted", "save"]):
            target_mode = entities.get("mode") or "Rail"
            target_sup = active_supplier_id or entities.get("supplier_id")
            return "switch_them", "find_alternatives", {
                "transport_mode": target_mode,
                "supplier_id": target_sup,
                "top_n": 5,
            }

        # 4. "Show shipments / which shipments?"
        if any(w in cleaned for w in ["shipments", "records", "list"]):
            return "show_shipments", "query_shipments", {
                "transport_mode": active_mode,
                "supplier_id": active_supplier_id,
                "limit": 5,
            }

        # 5. "Explain more"
        return "explain_more", last_tool, {}


# Global instance
intent_recognizer = IntentRecognizer()
