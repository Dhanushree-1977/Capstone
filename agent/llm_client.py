"""
LLM Client and API Integration Layer
Provides secure backend integration for Google Gemini (official google-genai SDK)
and OpenAI models (GPT-4o, GPT-4o-mini).
Keeps API keys securely on the backend (never exposed to frontend code).
Includes seamless local fallback if an API key is not configured or network is unavailable.
"""

import os
import json
import logging
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("CarbonIQ.LLMClient")


class LLMClient:
    """
    Secure backend LLM API client supporting Google Gemini (official google-genai SDK),
    OpenAI, and local grounded synthesis.
    Ensures zero key leakage to the frontend and provides local fallback.
    """

    PLACEHOLDERS = {
        "your_api_key_here",
        "sk-...",
        "your-key",
        "placeholder",
        "none",
        "",
        "unset",
    }

    def __init__(self):
        self.provider = os.getenv("LLM_PROVIDER", "").lower()
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.gemini_api_key = (
            os.getenv("GEMINI_API_KEY", "").strip()
            or os.getenv("GOOGLE_API_KEY", "").strip()
        )
        self.llm_api_key = os.getenv("LLM_API_KEY", "").strip()
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")

        # Auto-detect Gemini key if LLM_API_KEY is supplied with gemini provider
        if not self.gemini_api_key and self.provider == "gemini" and self.llm_api_key:
            if self.llm_api_key.lower() not in self.PLACEHOLDERS:
                self.gemini_api_key = self.llm_api_key

        # Resolve primary active key and provider
        if self.gemini_api_key and self.gemini_api_key.lower() not in self.PLACEHOLDERS:
            self.provider = "gemini"
            self.active_key = self.gemini_api_key
            self.model = os.getenv("GEMINI_MODEL", os.getenv("LLM_MODEL", "gemini-2.0-flash"))
        elif self.openai_api_key and self.openai_api_key.lower() not in self.PLACEHOLDERS:
            self.provider = "openai"
            self.active_key = self.openai_api_key
            self.model = os.getenv("OPENAI_MODEL", os.getenv("LLM_MODEL", "gpt-4o-mini"))
        else:
            self.provider = "local"
            self.active_key = ""
            self.model = os.getenv("LLM_MODEL", "local-grounded-engine")

        # Initialize official Google GenAI client if provider is gemini and valid key
        self.gemini_client = None
        if self.provider == "gemini" and self.active_key:
            try:
                from google import genai
                self.gemini_client = genai.Client(api_key=self.active_key)
                logger.info("Official Google GenAI SDK client initialized successfully with model %s", self.model)
            except Exception as e:
                logger.warning("Failed to initialize Google GenAI SDK client: %s", e)
                self.gemini_client = None

    def is_available(self) -> bool:
        """Checks if a valid, non-placeholder API key is configured and client is ready."""
        if not self.active_key or self.active_key.lower() in self.PLACEHOLDERS:
            return False
        if self.provider == "gemini" and self.gemini_client is None:
            return False
        return True

    def get_status(self) -> Dict[str, Any]:
        """Returns safe provider metadata without exposing sensitive credentials."""
        return {
            "provider": self.provider,
            "model": self.model,
            "is_active": self.is_available(),
            "status_label": (
                f"Active ({self.provider.upper()}: {self.model})"
                if self.is_available()
                else "CarbonIQ Local Grounded Engine (Active)"
            ),
        }

    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 750,
    ) -> Optional[str]:
        """
        Calls the LLM API using official Google GenAI SDK (for Gemini) or standard HTTP (for OpenAI).
        Returns the text response, or None if unavailable or on failure.
        """
        if not self.is_available():
            return None

        # 1. Google Gemini Provider
        if self.provider == "gemini" and self.gemini_client:
            try:
                from google.genai import types

                prompt_parts = []
                if system_prompt:
                    prompt_parts.append(f"System Instructions:\n{system_prompt}\n")
                for m in messages:
                    role = m.get("role", "user").capitalize()
                    content = m.get("content", "")
                    prompt_parts.append(f"{role}: {content}")

                combined_prompt = "\n\n".join(prompt_parts)

                config = types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                )
                response = self.gemini_client.models.generate_content(
                    model=self.model,
                    contents=combined_prompt,
                    config=config,
                )
                if response and response.text:
                    return response.text.strip()
            except Exception as e:
                logger.warning("Google GenAI chat completion failed: %s", e)
                return None

        # 2. OpenAI Provider
        elif self.provider == "openai":
            full_messages = []
            if system_prompt:
                full_messages.append({"role": "system", "content": system_prompt})
            full_messages.extend(messages)

            try:
                import requests

                headers = {
                    "Authorization": f"Bearer {self.active_key}",
                    "Content-Type": "application/json",
                }
                payload = {
                    "model": self.model,
                    "messages": full_messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                endpoint = f"{self.base_url}/chat/completions"
                response = requests.post(endpoint, headers=headers, json=payload, timeout=8)
                if response.status_code == 200:
                    data = response.json()
                    content = data.get("choices", [{}])[0].get("message", {}).get("content")
                    if content:
                        return content.strip()
                else:
                    logger.warning("OpenAI API returned status %s: %s", response.status_code, response.text[:200])
            except Exception as e:
                logger.warning("OpenAI API call failed, falling back to local synthesis: %s", e)

        return None

    def call_tool_with_gemini(
        self,
        user_question: str,
        conversation_history: List[Dict[str, Any]],
        tools_map: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """
        Executes native Google Gemini function calling using validated tool schemas.
        Returns tool execution result and synthesized explanation, or None on fallback.
        """
        if not self.is_available() or self.provider != "gemini" or not self.gemini_client:
            return None

        try:
            from google.genai import types
            from agent.tool_schemas import get_gemini_tools

            gemini_tools = get_gemini_tools()
            system_instruction = (
                "You are the CarbonIQ enterprise AI sustainability agent. "
                "Analyze user queries and call the appropriate tool with validated arguments. "
                "Never invent shipment numbers, supplier ratings, or carbon statistics. "
                "Rely strictly on tool outputs."
            )

            config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.1,
                tools=gemini_tools,
            )

            # Call Gemini
            response = self.gemini_client.models.generate_content(
                model=self.model,
                contents=user_question,
                config=config,
            )

            # Check for function calls
            if response and response.function_calls:
                call = response.function_calls[0]
                fn_name = call.name
                fn_args = dict(call.args) if call.args else {}

                if fn_name in tools_map:
                    tool_fn = tools_map[fn_name]
                    tool_result = tool_fn(**fn_args)
                    return {
                        "tool_name": fn_name,
                        "tool_kwargs": fn_args,
                        "tool_result": tool_result,
                        "raw_response": response,
                    }

        except Exception as e:
            logger.warning("Gemini tool calling encountered an exception: %s", e)

        return None


# Global singleton instance
llm_client = LLMClient()
