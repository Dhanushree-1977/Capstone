"""
Test Suite for Context-Aware Conversational CarbonIQ AI Assistant
Validates:
  1. Natural greeting recognition (Hi, Hii, Hello, Hey, Good morning, Good afternoon, Good evening,
     How are you?, Thank you, Bye - no carbon statistics dumped).
  2. Multi-intent recognition (Emissions, Shipments, Transportation, Suppliers, Forecasting, Optimization, ESG).
  3. Context-aware multi-turn conversations & follow-up resolution:
     - "Which transportation mode contributes the most emissions?" -> "Why?" -> "What can we do to reduce it?" -> "What about road transport?"
     - Supplier hotspots -> "Why?" -> "How to fix that?"
  4. Data provenance tags (Verified Measured Data vs ML Forecast Projection vs Illustrative Scenario Simulation).
  5. Scope guardrails and non-existent shipment lookups.
"""

import unittest
from agent.agent import CarbonAgent
from agent.intent_recognizer import IntentType


class TestConversationalCarbonIQ(unittest.TestCase):

    def setUp(self):
        self.agent = CarbonAgent()
        self.session_id = "test_conversation_session"
        self.agent.clear_context(self.session_id)

    def tearDown(self):
        self.agent.clear_context(self.session_id)

    # -------------------------------------------------------------
    # 1. Greeting Handling (Section 2)
    # -------------------------------------------------------------
    def test_all_specified_greetings(self):
        """Validates all greetings specified in the master development prompt."""
        greetings = [
            ("Hi", "Hello! Welcome to CarbonIQ"),
            ("Hii", "Hello! Welcome to CarbonIQ"),
            ("Hello", "Hello! Welcome to CarbonIQ"),
            ("Hey", "Hello! Welcome to CarbonIQ"),
            ("Good morning", "Good morning! Ready to explore your sustainability insights?"),
            ("Good afternoon", "Good afternoon! Ready to explore your sustainability insights?"),
            ("Good evening", "Good evening! Ready to review your sustainability performance"),
            ("How are you?", "I'm doing well, thank you"),
            ("Thank you", "You're welcome! Happy to help you build a more sustainable supply chain"),
            ("Bye", "Goodbye! Feel free to return anytime"),
        ]
        for greeting_text, expected_phrase in greetings:
            sess_id = f"greet_sess_{greeting_text.replace(' ', '_')}"
            res = self.agent.execute_query(greeting_text, session_id=sess_id)
            self.assertEqual(res["tool_used"], "system_greeting", f"Failed tool check for greeting '{greeting_text}'")
            self.assertIn(expected_phrase.lower(), res["answer"].lower(), f"Expected phrase not found in response for '{greeting_text}'")
            # Ensure no carbon statistics or dump tables
            self.assertNotIn("tonnes co2e", res["answer"].lower())
            self.assertNotIn("464.1", res["answer"])
            self.assertNotIn("2,512", res["answer"])
            self.assertFalse(res["is_demo_data"])

    def test_mixed_greeting_and_question(self):
        res = self.agent.execute_query("Good morning, what will our emissions be next quarter?", session_id=self.session_id)
        self.assertEqual(res["tool_used"], "forecast_emissions")
        self.assertIn("Good morning", res["answer"])
        self.assertIn("Forecasting", res["answer"])

    # -------------------------------------------------------------
    # 2. Intelligent Intent Recognition (Section 3)
    # -------------------------------------------------------------
    def test_intents_across_categories(self):
        cases = [
            ("Which supplier has the highest emissions?", "generate_report", IntentType.SUPPLIERS),
            ("Which transport mode has the highest emissions?", "generate_report", IntentType.TRANSPORT),
            ("Which transportation mode contributes the most emissions?", "generate_report", IntentType.TRANSPORT),
            ("What will our emissions be next quarter?", "forecast_emissions", IntentType.FORECASTING),
            ("How can we reduce our carbon emissions from air freight?", "find_alternatives", IntentType.OPTIMIZATION),
            ("Generate an executive carbon report for management", "generate_report", IntentType.ESG_REPORTS),
            ("Explain Scope 1, Scope 2 and Scope 3 emissions", "generate_report", IntentType.EMISSIONS),
            ("Calculate emissions for 10 tonnes over 1200 km by road", "calculate_emissions", IntentType.CALCULATION),
            ("Show me recent shipments", "query_shipments", IntentType.SHIPMENTS),
            ("Compare our delivery routes", "query_shipments", IntentType.SHIPMENTS),
        ]
        for query, expected_tool, expected_intent in cases:
            sess = f"case_sess_{expected_intent.value}"
            res = self.agent.execute_query(query, session_id=sess)
            self.assertEqual(res["tool_used"], expected_tool, f"Query '{query}' failed tool check")
            self.assertEqual(res["intent"], expected_intent.value, f"Query '{query}' failed intent check")

    # -------------------------------------------------------------
    # 3. Context-Aware Conversation (Section 4 Example Flow)
    # -------------------------------------------------------------
    def test_prompt_example_conversation_flow(self):
        """
        Executes the exact example flow from Section 4 of the master prompt:
        User: Which transportation mode contributes the most emissions?
        Assistant: Explains Air freight share (80.5%).
        User: Why?
        Assistant: Explains fuel burn, cruising altitude, calculation boundaries.
        User: What can we do to reduce it?
        Assistant: Explains modal shift, consolidation, trade-offs.
        User: What about road transport?
        Assistant: Compares road transport factors and emissions.
        """
        # Turn 1
        t1 = self.agent.execute_query("Which transportation mode contributes the most emissions?", session_id=self.session_id)
        self.assertEqual(t1["intent"], "transport")
        self.assertIn("Air freight", t1["answer"])
        self.assertIn("80.5%", t1["answer"])

        # Turn 2: Follow-up "Why?"
        t2 = self.agent.execute_query("Why?", session_id=self.session_id)
        self.assertEqual(t2["intent"], "follow_up")
        self.assertIn("Air freight can have higher emissions", t2["answer"])
        self.assertIn("0.60 kg CO2e/tonne-km", t2["answer"])

        # Turn 3: Follow-up "What can we do to reduce it?"
        t3 = self.agent.execute_query("What can we do to reduce it?", session_id=self.session_id)
        self.assertEqual(t3["intent"], "follow_up")
        self.assertIn("Decarbonization Roadmap", t3["answer"])
        self.assertIn("Modal Shift", t3["answer"])

        # Turn 4: Follow-up "What about road transport?"
        t4 = self.agent.execute_query("What about road transport?", session_id=self.session_id)
        self.assertEqual(t4["intent"], "follow_up")
        self.assertIn("Road Transport", t4["answer"])
        self.assertIn("0.1", t4["answer"])
        self.assertIn("83.3% lower", t4["answer"])

    def test_supplier_multi_turn_flow(self):
        """Validates contextual follow-up for suppliers."""
        # Turn 1
        t1 = self.agent.execute_query("Which supplier has the highest emissions?", session_id=self.session_id)
        self.assertIn("Nile Industrial Supply", t1["answer"])

        # Turn 2: "Why?"
        t2 = self.agent.execute_query("Why?", session_id=self.session_id)
        self.assertIn("Root Cause", t2["answer"])
        self.assertIn("Nile Industrial Supply", t2["answer"])

        # Turn 3: "How can we fix that?"
        t3 = self.agent.execute_query("How can we fix that?", session_id=self.session_id)
        self.assertIn("Decarbonization", t3["answer"])

    # -------------------------------------------------------------
    # 4. Data Provenance & Distinction (Demo vs Measured)
    # -------------------------------------------------------------
    def test_data_classification_provenance(self):
        # Measured data
        res_measured = self.agent.execute_query("What were total emissions last month?", session_id=self.session_id)
        self.assertEqual(res_measured["data_classification"], "Verified Measured Data")
        self.assertFalse(res_measured["is_demo_data"])

        # ML Forecast
        res_forecast = self.agent.execute_query("Forecast our carbon emissions for the next 3 months", session_id=self.session_id)
        self.assertEqual(res_forecast["data_classification"], "ML Forecast Projection")
        self.assertTrue(res_forecast["is_demo_data"])

        # Scenario Simulation
        res_sim = self.agent.execute_query("Recommend alternative transport modes with cost and delay trade-offs", session_id=self.session_id)
        self.assertEqual(res_sim["data_classification"], "Illustrative Scenario Simulation")
        self.assertTrue(res_sim["is_demo_data"])

    # -------------------------------------------------------------
    # 5. Out of Scope and Non-Existent Entity Guardrails
    # -------------------------------------------------------------
    def test_out_of_scope_query(self):
        res = self.agent.execute_query("Can you give me a recipe for delicious chocolate cake?", session_id=self.session_id)
        self.assertEqual(res["tool_used"], "out_of_scope")
        self.assertIn("Scope Notice", res["answer"])
        self.assertIn("outside my domain", res["answer"])

    def test_nonexistent_shipment_lookup(self):
        res = self.agent.execute_query("Show details for shipment SHP9999", session_id=self.session_id)
        self.assertEqual(res["tool_used"], "query_shipments")
        self.assertIn("No shipment matching ID", res["answer"])
        self.assertIn("SHP9999", res["answer"])


if __name__ == "__main__":
    unittest.main()
