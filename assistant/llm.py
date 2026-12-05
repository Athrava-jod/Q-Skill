"""Optional LLM conversational reasoning and multi-turn memory."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

import requests

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Raised when an LLM request fails."""


@dataclass
class ConversationMemory:
    """Tracks recent dialogue turns and active contextual entities."""

    max_turns: int = 12
    turns: list[dict[str, str]] = field(default_factory=list)
    last_city: str | None = None
    last_news_category: str | None = None
    last_list_name: str | None = None

    def add_turn(self, role: str, text: str) -> None:
        clean = text.strip()
        if not clean:
            return
        self.turns.append({"role": role, "text": clean})
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns :]

    def clear(self) -> None:
        self.turns.clear()
        self.last_city = None
        self.last_news_category = None
        self.last_list_name = None


class LLMClient:
    """Lightweight REST client supporting Gemini, OpenAI, and local Ollama."""

    def __init__(
        self,
        provider: str = "auto",
        model: str | None = None,
        ollama_url: str = "http://localhost:11434",
        assistant_name: str = "Nova",
        timeout: float = 12.0,
        session: requests.Session | None = None,
    ) -> None:
        self.provider = provider.lower().strip()
        self.model = model
        self.ollama_url = ollama_url.rstrip("/")
        self.assistant_name = assistant_name
        self.timeout = timeout
        self.session = session or requests.Session()

    def resolve_provider(self) -> str | None:
        """Return the active provider name or None if none is configured."""
        if self.provider == "none":
            return None
        if self.provider in {"gemini", "openai", "ollama"}:
            return self.provider
        if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            return "gemini"
        if os.environ.get("OPENAI_API_KEY"):
            return "openai"
        return None

    def is_available(self) -> bool:
        return self.resolve_provider() is not None

    def ask(
        self,
        prompt: str,
        memory: ConversationMemory | None = None,
    ) -> str | None:
        """Query the configured LLM provider and return a concise spoken reply."""
        active = self.resolve_provider()
        if active is None:
            return None

        system_instruction = (
            f"You are {self.assistant_name}, a helpful voice-activated personal assistant. "
            "Respond clearly and concisely in 1 to 3 sentences suitable for text-to-speech. "
            "Avoid markdown formatting, bullet points, or emojis."
        )

        if active == "gemini":
            return self._ask_gemini(prompt, system_instruction, memory)
        if active == "openai":
            return self._ask_openai(prompt, system_instruction, memory)
        if active == "ollama":
            return self._ask_ollama(prompt, system_instruction, memory)
        return None

    def _ask_gemini(
        self,
        prompt: str,
        system_instruction: str,
        memory: ConversationMemory | None,
    ) -> str:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set.")
        model = self.model or "gemini-2.5-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

        contents = []
        if memory:
            for turn in memory.turns[-6:]:
                role = "user" if turn["role"] == "user" else "model"
                contents.append({"role": role, "parts": [{"text": turn["text"]}]})
        contents.append({"role": "user", "parts": [{"text": prompt}]})

        payload = {
            "system_instruction": {"parts": [{"text": system_instruction}]},
            "contents": contents,
        }
        try:
            resp = self.session.post(
                url,
                params={"key": api_key},
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            raise LLMError(f"Gemini request failed: {exc}") from exc

        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMError("Gemini returned no candidates.")
        parts = candidates[0].get("content", {}).get("parts") or []
        text = " ".join(str(p.get("text", "")) for p in parts).strip()
        if not text:
            raise LLMError("Gemini returned an empty response.")
        return text

    def _ask_openai(
        self,
        prompt: str,
        system_instruction: str,
        memory: ConversationMemory | None,
    ) -> str:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise LLMError("OPENAI_API_KEY is not set.")
        model = self.model or "gpt-4o-mini"
        messages = [{"role": "system", "content": system_instruction}]
        if memory:
            for turn in memory.turns[-6:]:
                role = "user" if turn["role"] == "user" else "assistant"
                messages.append({"role": role, "content": turn["text"]})
        messages.append({"role": "user", "content": prompt})

        try:
            resp = self.session.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"model": model, "messages": messages, "temperature": 0.4},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            raise LLMError(f"OpenAI request failed: {exc}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise LLMError("OpenAI returned no choices.")
        return str(choices[0]["message"]["content"]).strip()

    def _ask_ollama(
        self,
        prompt: str,
        system_instruction: str,
        memory: ConversationMemory | None,
    ) -> str:
        model = self.model or "llama3.2"
        messages = [{"role": "system", "content": system_instruction}]
        if memory:
            for turn in memory.turns[-6:]:
                role = "user" if turn["role"] == "user" else "assistant"
                messages.append({"role": role, "content": turn["text"]})
        messages.append({"role": "user", "content": prompt})

        try:
            resp = self.session.post(
                f"{self.ollama_url}/api/chat",
                json={"model": model, "messages": messages, "stream": False},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc

        message = data.get("message") or {}
        text = str(message.get("content") or "").strip()
        if not text:
            raise LLMError("Ollama returned an empty response.")
        return text
