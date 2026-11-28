"""
Live CarbonIQ Assistant Execution Demonstration Runner
Executes real end-to-end conversational queries through CarbonAgent
and displays full responses, intent classification, grounded tools, and context state.
"""

import sys
import time
from agent.agent import agent_instance

def run_turn(agent, session_id, user_text):
    print(f"\n{'='*80}")
    print(f"👤 USER: \"{user_text}\"")
    print(f"{'-'*80}")
    res = agent.execute_query(user_text, session_id=session_id)
    print(f"🏷️  INTENT        : {res['intent']}")
    print(f"🔧 TOOL USED     : {res['tool_used']}")
    print(f"⏱️  LATENCY       : {res['response_ms']} ms")
    print(f"📊 DATA CLASS    : {res['data_classification']}")
    print(f"🤖 ASSISTANT RESPONSE:\n")
    print(res['answer'])
    if res.get('suggested_followups'):
        print(f"\n💡 SUGGESTIONS: {res['suggested_followups'][:3]}")
    print(f"{'='*80}\n")
    time.sleep(0.05)

def main():
    print("*" * 80)
    print("      CARBONIQ AI CONTEXT-AWARE CONVERSATIONAL ASSISTANT LIVE EXECUTION")
    print("*" * 80)

    # -------------------------------------------------------------
    # 1. GREETING HANDLING (NO STATS DUMPED)
    # -------------------------------------------------------------
    print("\n>>> TEST SUITE 1: GREETING & COURTESY RECOGNITION <<<")
    greetings = ["Hi", "Good morning", "How are you?", "Thank you", "Bye"]
    for g in greetings:
        run_turn(agent_instance, "session_greet", g)

    # -------------------------------------------------------------
    # 2. SECTION 4 CONTEXT-AWARE MULTI-TURN FLOW
    # -------------------------------------------------------------
    print("\n>>> TEST SUITE 2: MULTI-TURN CONVERSATION WITH CONTEXT TRACKING <<<")
    agent_instance.clear_context("session_context_transport")
    run_turn(agent_instance, "session_context_transport", "Which transportation mode contributes the most emissions?")
    run_turn(agent_instance, "session_context_transport", "Why?")
    run_turn(agent_instance, "session_context_transport", "What can we do to reduce it?")
    run_turn(agent_instance, "session_context_transport", "What about road transport?")

    # -------------------------------------------------------------
    # 3. SUPPLIER INTELLIGENCE & ROOT CAUSE FOLLOW-UP
    # -------------------------------------------------------------
    print("\n>>> TEST SUITE 3: SUPPLIER INTELLIGENCE & FOLLOW-UP RESOLUTION <<<")
    agent_instance.clear_context("session_context_supplier")
    run_turn(agent_instance, "session_context_supplier", "Which supplier has the highest emissions?")
    run_turn(agent_instance, "session_context_supplier", "Why?")
    run_turn(agent_instance, "session_context_supplier", "How can we fix that?")

    # -------------------------------------------------------------
    # 4. DOMAIN INTELLIGENCE MODULES (SCOPES, ROUTES, FORECAST, ESG)
    # -------------------------------------------------------------
    print("\n>>> TEST SUITE 4: DOMAIN MODULES & GUARDRAILS <<<")
    run_turn(agent_instance, "session_domains", "Explain Scope 1, Scope 2 and Scope 3 emissions")
    run_turn(agent_instance, "session_domains", "Compare our delivery routes")
    run_turn(agent_instance, "session_domains", "What will our emissions be next quarter?")
    run_turn(agent_instance, "session_domains", "Calculate emissions for 10 tonnes over 1200 km by road")
    run_turn(agent_instance, "session_domains", "Can you give me a recipe for chocolate cake?")

if __name__ == "__main__":
    main()
