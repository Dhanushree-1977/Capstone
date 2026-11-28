"""
Context Awareness and Conversation Memory Manager
Tracks multi-turn conversation state, active topics, entities (suppliers, modes, shipments),
and resolves contextual follow-ups ("why?", "explain more", "what about road transport?").
"""

from datetime import datetime
from typing import Any, Dict, List, Optional


class ConversationSession:
    """Represents a single conversational session with memory and active state."""

    def __init__(self, session_id: str = "default"):
        self.session_id = session_id
        self.history: List[Dict[str, Any]] = []
        self.active_topic: Optional[str] = None
        self.active_mode: Optional[str] = None
        self.active_supplier_id: Optional[str] = None
        self.active_supplier_name: Optional[str] = None
        self.active_shipment_id: Optional[str] = None
        self.active_period: Optional[str] = None
        self.last_intent: Optional[str] = None
        self.last_tool: Optional[str] = None
        self.last_tool_output: Optional[Dict[str, Any]] = None
        self.last_question: Optional[str] = None
        self.last_answer: Optional[str] = None

    def add_turn(
        self,
        user_message: str,
        assistant_message: str,
        intent: str,
        tool_used: str,
        tool_output: Optional[Dict[str, Any]] = None,
        entities: Optional[Dict[str, Any]] = None,
    ):
        """Records a completed conversation turn and updates active contextual state."""
        timestamp = datetime.now().isoformat()
        entities = entities or {}

        # Append messages
        self.history.append({
            "role": "user",
            "content": user_message,
            "timestamp": timestamp,
        })
        self.history.append({
            "role": "assistant",
            "content": assistant_message,
            "intent": intent,
            "tool_used": tool_used,
            "timestamp": timestamp,
        })

        # Update last state
        self.last_question = user_message
        self.last_answer = assistant_message
        self.last_intent = intent
        self.last_tool = tool_used
        self.last_tool_output = tool_output

        # Update active entities
        if entities.get("mode"):
            self.active_mode = entities["mode"]
        if entities.get("supplier_id"):
            self.active_supplier_id = entities["supplier_id"]
        if entities.get("supplier_name"):
            self.active_supplier_name = entities["supplier_name"]
        if entities.get("shipment_id"):
            self.active_shipment_id = entities["shipment_id"]

        # Derive active topic from intent, tool, or content
        q_lower = user_message.lower()
        if "supplier" in q_lower or intent == "suppliers":
            self.active_topic = "supplier_hotspots"
            if tool_output and isinstance(tool_output, dict):
                top_sups = tool_output.get("top_suppliers", [])
                if top_sups and not self.active_supplier_name:
                    self.active_supplier_name = top_sups[0].get("SUPPLIER_NAME")
                    self.active_supplier_id = top_sups[0].get("SUPPLIER_ID")
        elif "air" in q_lower or entities.get("mode") == "Air":
            self.active_topic = "air_transport"
            self.active_mode = "Air"
        elif "road" in q_lower or entities.get("mode") == "Road":
            self.active_topic = "road_transport"
            self.active_mode = "Road"
        elif "rail" in q_lower or entities.get("mode") == "Rail":
            self.active_topic = "rail_transport"
            self.active_mode = "Rail"
        elif "sea" in q_lower or entities.get("mode") == "Sea":
            self.active_topic = "sea_transport"
            self.active_mode = "Sea"
        elif "mode" in q_lower or intent == "transport":
            self.active_topic = "transport_modes"
            if not self.active_mode:
                self.active_mode = "Air"
        elif "quarter" in q_lower or "q4" in q_lower or "spike" in q_lower:
            self.active_topic = "q4_spike"
        elif intent == "forecasting" or "forecast" in q_lower or "predict" in q_lower:
            self.active_topic = "forecast"
        elif intent == "optimization" or "reduce" in q_lower or "alternative" in q_lower:
            self.active_topic = "alternatives"
        elif intent == "esg_reports" or "esg" in q_lower or "report" in q_lower:
            self.active_topic = "esg_reports"
        elif intent == "shipments" or "shipment" in q_lower or "route" in q_lower:
            self.active_topic = "shipments"
        elif intent == "emissions" or "emission" in q_lower or "scope" in q_lower:
            self.active_topic = "emissions"

    def get_context_snapshot(self) -> Dict[str, Any]:
        """Returns a snapshot of the current conversational context for the intent recognizer."""
        return {
            "active_topic": self.active_topic,
            "active_mode": self.active_mode,
            "active_supplier_id": self.active_supplier_id,
            "active_supplier_name": self.active_supplier_name,
            "active_shipment_id": self.active_shipment_id,
            "active_period": self.active_period,
            "last_intent": self.last_intent,
            "last_tool": self.last_tool,
            "last_question": self.last_question,
            "turns_count": len(self.history) // 2,
        }

    def get_chat_history(self, max_messages: int = 10) -> List[Dict[str, str]]:
        """Returns the recent message history in standard chat format."""
        sliced = self.history[-max_messages:] if len(self.history) > max_messages else self.history
        return [{"role": m["role"], "content": m["content"]} for m in sliced]

    def clear(self):
        """Resets conversation history and context state."""
        self.history = []
        self.active_topic = None
        self.active_mode = None
        self.active_supplier_id = None
        self.active_supplier_name = None
        self.active_shipment_id = None
        self.active_period = None
        self.last_intent = None
        self.last_tool = None
        self.last_tool_output = None
        self.last_question = None
        self.last_answer = None


class ContextManager:
    """Manages multi-user or multi-session conversation contexts."""

    def __init__(self):
        self.sessions: Dict[str, ConversationSession] = {}

    def get_session(self, session_id: str = "default") -> ConversationSession:
        """Retrieves or creates a session by ID."""
        if session_id not in self.sessions:
            self.sessions[session_id] = ConversationSession(session_id)
        return self.sessions[session_id]

    def clear_session(self, session_id: str = "default"):
        """Clears the specified session memory."""
        if session_id in self.sessions:
            self.sessions[session_id].clear()


# Global singleton instance
context_manager = ContextManager()
