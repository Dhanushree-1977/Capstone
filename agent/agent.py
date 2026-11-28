"""
Agent Core and Routing Assistant
Member 2 Task - Agent Core, Intent Routing, Tool Execution, and Chat Logging
Enhanced with Context-Aware Conversational AI, Modular Intent Recognition,
Session Memory, and Secure Backend LLM Integration.
"""

import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple
from dotenv import load_dotenv

from agent import agent_tools
from agent.context_manager import context_manager
from agent.intent_recognizer import intent_recognizer, IntentResult, IntentType
from agent.llm_client import llm_client
from agent.response_generator import response_generator
from src.query_functions import log_chat_interaction, update_chat_feedback

load_dotenv()


class CarbonAgent:
    """
    Intelligent Context-Aware Conversational Agent for Supply-Chain Carbon Footprint Management.
    Understands user intent, tracks multi-turn conversational context, executes grounded tools,
    and synthesizes explainable business answers.
    """

    def __init__(self):
        self.tools = {
            "forecast_emissions": agent_tools.forecast_emissions,
            "find_alternatives": agent_tools.find_alternatives,
            "generate_report": agent_tools.generate_report,
            "query_shipments": agent_tools.query_shipments,
            "calculate_emissions": agent_tools.calculate_emissions,
            "predict_missing_emissions": agent_tools.predict_missing_emissions,
            "dynamic_sql_query": agent_tools.dynamic_sql_query,
            "get_sourcing_recommendations": agent_tools.get_sourcing_recommendations,
            "simulate_budget": agent_tools.simulate_budget,
            "detect_anomalies": agent_tools.detect_anomalies,
            "simulate_what_if": agent_tools.simulate_what_if,
            "get_supplier_scorecards_tool": agent_tools.get_supplier_scorecards_tool,
            "get_goals_status": agent_tools.get_goals_status,
            "analyze_root_cause_tool": agent_tools.analyze_root_cause_tool,
            "get_recommendations_tool": agent_tools.get_recommendations_tool,
        }

    def route_intent(
        self, question: str, context: Optional[Dict[str, Any]] = None
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Routes the user question to the most appropriate tool and extracts arguments.
        Maintains complete backward compatibility with existing benchmarks.
        """
        result = intent_recognizer.recognize(question, context=context)
        return result.target_tool, result.tool_kwargs

    def execute_query(
        self,
        question: str,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        session_id: str = "default",
    ) -> Dict[str, Any]:
        """
        Executes a question through context-aware routing, tool execution,
        synthesis with data provenance distinction, and logs to CARBON.CHAT_LOGS.
        """
        start_time = time.time()
        session = context_manager.get_session(session_id)

        # Synchronize conversation history from UI if session is empty but history provided
        if conversation_history and len(session.history) == 0:
            for item in conversation_history:
                if item.get("role") in ("user", "assistant") and item.get("tool_used") != "system":
                    session.history.append({
                        "role": item["role"],
                        "content": item["content"],
                        "intent": "synced",
                        "tool_used": item.get("tool_used", "system"),
                        "timestamp": "",
                    })

        context_snapshot = session.get_context_snapshot()

        # 1. Intent Recognition & Entity Extraction
        intent_result: IntentResult = intent_recognizer.recognize(
            question, context=context_snapshot
        )
        tool_name = intent_result.target_tool
        tool_kwargs = intent_result.tool_kwargs

        # 1b. Check if Gemini Native Tool Calling is active (when API key is provided)
        gemini_result = None
        if (
            llm_client.is_available()
            and not intent_result.is_pure_greeting
            and intent_result.intent != IntentType.OUT_OF_SCOPE
        ):
            gemini_result = llm_client.call_tool_with_gemini(
                user_question=question,
                conversation_history=session.get_chat_history(),
                tools_map=self.tools,
            )

        # 2. Tool Execution
        if gemini_result:
            tool_name = gemini_result["tool_name"]
            tool_kwargs = gemini_result["tool_kwargs"]
            tool_result = gemini_result["tool_result"]
        elif tool_name in self.tools:
            tool_fn = self.tools[tool_name]
            try:
                tool_result = tool_fn(**tool_kwargs)
            except Exception as err:
                tool_result = {
                    "status": "error",
                    "tool": tool_name,
                    "error": str(err),
                    "summary": f"Tool execution failed: {str(err)}",
                }
        elif tool_name == "system_greeting":
            tool_result = {
                "status": "success",
                "tool": "system_greeting",
                "summary": "User greeting handled without carbon statistics.",
            }
        elif tool_name == "out_of_scope":
            tool_result = {
                "status": "success",
                "tool": "out_of_scope",
                "query": question,
                "summary": "Out-of-scope query identified and politely addressed.",
            }
        else:
            tool_result = agent_tools.generate_report()
            tool_name = "generate_report"

        # 3. Context-Aware Synthesis & Grounded Formatting
        synth_data = response_generator.generate(
            intent_result=intent_result,
            tool_output=tool_result,
            context_snapshot=context_snapshot,
            recent_history=session.get_chat_history(),
        )

        answer = synth_data["answer"]
        data_classification = synth_data["data_classification"]
        is_demo_data = synth_data["is_demo_data"]
        suggested_followups = synth_data.get("suggested_followups", [])

        elapsed_ms = int((time.time() - start_time) * 1000)

        # 4. Update Conversational Memory
        session.add_turn(
            user_message=question,
            assistant_message=answer,
            intent=intent_result.intent.value,
            tool_used=tool_name,
            tool_output=tool_result,
            entities=intent_result.entities,
        )

        # 5. Log to CARBON.CHAT_LOGS
        log_id = log_chat_interaction(
            question=question,
            tool_used=tool_name,
            answer=answer,
            response_ms=elapsed_ms,
            feedback=None,
        )

        return {
            "log_id": log_id,
            "question": question,
            "intent": intent_result.intent.value,
            "tool_used": tool_name,
            "tool_output": tool_result,
            "answer": answer,
            "response_ms": elapsed_ms,
            "data_classification": data_classification,
            "is_demo_data": is_demo_data,
            "suggested_followups": suggested_followups,
        }

    def clear_context(self, session_id: str = "default"):
        """Clears memory for a conversation session."""
        context_manager.clear_session(session_id)


# Global instance
agent_instance = CarbonAgent()


def ask_agent(question: str) -> Dict[str, Any]:
    return agent_instance.execute_query(question)


if __name__ == "__main__":
    print("Testing Enhanced CarbonIQ AI Assistant...")
    
    # 1. Test Greeting (no carbon stats)
    greet_res = ask_agent("Hello good morning")
    print(f"\n[Greeting Response]:\n{greet_res['answer']}\n(Tool: {greet_res['tool_used']})")
    
    # 2. Test Grounded Hotspots
    res = ask_agent("Which supplier has the highest emissions?")
    print(f"\n[Supplier Query]:\n{res['answer']}\n(Tool: {res['tool_used']})")
    
    # 3. Test Context Follow-Up: "Why?"
    res_why = ask_agent("Why?")
    print(f"\n[Follow-Up 'Why?']:\n{res_why['answer']}\n(Tool: {res_why['tool_used']})")
    
    # 4. Test Context Follow-Up: "What about road transport?"
    res_road = ask_agent("What about road transport?")
    print(f"\n[Follow-Up 'What about road?']:\n{res_road['answer']}\n(Tool: {res_road['tool_used']})")
