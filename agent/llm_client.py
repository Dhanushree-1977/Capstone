"""
LLM Client and API Integration Layer
Provides a secure backend integration layer for real LLMs (such as OpenAI GPT-4o / GPT-4o-mini).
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
    Secure backend LLM API client supporting OpenAI, Azure, and compatible providers.
    Ensures zero key leakage to the frontend and provides local fallback.
    """

    def __init__(self):
        self.provider = os.getenv("LLM_PROVIDER", "").lower()
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.llm_api_key = os.getenv("LLM_API_KEY", "").strip()
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        
        # Determine active key
        self.active_key = self.openai_api_key or self.llm_api_key
        
        # Determine provider and model
        if self.openai_api_key and not self.provider:
            self.provider = "openai"
        elif not self.provider:
            self.provider = "local"

        if self.provider == "openai":
            self.model = os.getenv("OPENAI_MODEL", os.getenv("LLM_MODEL", "gpt-4o-mini"))
        elif self.provider == "gemini":
            self.model = os.getenv("LLM_MODEL", "gemini-1.5-flash")
        else:
            self.model = os.getenv("LLM_MODEL", "local-grounded-engine")

    def is_available(self) -> bool:
        """Checks if a valid, non-placeholder API key is configured."""
        if not self.active_key:
            return False
        # Filter out common placeholder keys
        placeholders = {"your_api_key_here", "sk-...", "your-key", "placeholder", "none"}
        if self.active_key.lower() in placeholders:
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
        Calls the LLM API using standard backend HTTP requests.
        Returns the text response, or None if unavailable or on failure.
        """
        if not self.is_available():
            return None

        # Build message payload
        full_messages = []
        if system_prompt:
            full_messages.append({"role": "system", "content": system_prompt})
        full_messages.extend(messages)

        try:
            import requests  # standard library / installed dependency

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
                logger.warning(
                    "LLM API returned status %s: %s",
                    response.status_code,
                    response.text[:200],
                )
        except Exception as e:
            logger.warning("LLM API call failed, falling back to local synthesis: %s", e)

        return None


# Global singleton instance
llm_client = LLMClient()
