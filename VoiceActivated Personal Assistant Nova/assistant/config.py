"""Configuration settings and JSON persistence for the Voice-Activated Personal Assistant."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class AssistantConfig:
    """Runtime configuration for speech, tasks, LLM, web dashboard, and persistence."""

    assistant_name: str = "Nova"
    wake_words: tuple[str, ...] = (
        "hey nova",
        "okay nova",
        "ok nova",
        "nova",
        "hey assistant",
        "assistant",
    )
    require_wake_word: bool = True
    conversation_window_seconds: float = 12.0
    chimes_enabled: bool = True

    # Weather settings
    default_city: str | None = None
    temperature_unit: str = "celsius"  # "celsius" or "fahrenheit"

    # News settings
    news_default_category: str = "general"
    news_headline_count: int = 3

    # Storage paths
    config_file: Path = field(default_factory=lambda: Path("data/config.json"))
    reminders_file: Path = field(default_factory=lambda: Path("data/reminders.json"))
    timers_file: Path = field(default_factory=lambda: Path("data/timers.json"))
    notes_file: Path = field(default_factory=lambda: Path("data/notes.json"))
    reminder_poll_interval: float = 0.5

    # Text-to-Speech settings
    tts_enabled: bool = True
    tts_backend: str = "pyttsx3"  # "pyttsx3" or "edge"
    tts_rate: int = 180
    tts_volume: float = 1.0
    tts_voice_index: int | None = None
    edge_voice: str = "en-US-AriaNeural"

    # Speech-to-Text settings
    stt_backend: str = "google"  # "google", "whisper", or "auto"
    whisper_model: str = "base.en"
    stt_timeout: float = 5.0
    stt_phrase_time_limit: float = 8.0
    stt_ambient_duration: float = 0.5
    stt_language: str = "en-US"
    mic_device_index: int | None = None

    # Optional LLM reasoning fallback
    llm_provider: str = "auto"  # "auto", "gemini", "openai", "ollama", or "none"
    llm_model: str | None = None
    ollama_url: str = "http://localhost:11434"

    # Web Companion Dashboard
    web_host: str = "127.0.0.1"
    web_port: int = 8765

    # Networking
    request_timeout: float = 10.0

    def to_dict(self) -> dict:
        data = asdict(self)
        for key in ("config_file", "reminders_file", "timers_file", "notes_file"):
            data[key] = str(data[key])
        data["wake_words"] = list(self.wake_words)
        return data

    def save(self, path: Path | None = None) -> Path:
        target = path or self.config_file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str = Path("data/config.json")) -> AssistantConfig:
        target = Path(path)
        if not target.exists():
            return cls(config_file=target)
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to parse config at %s (%s); using defaults.", target, exc)
            return cls(config_file=target)

        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        for key in ("config_file", "reminders_file", "timers_file", "notes_file"):
            if key in filtered and filtered[key] is not None:
                filtered[key] = Path(filtered[key])
        if "wake_words" in filtered and isinstance(filtered["wake_words"], list):
            filtered["wake_words"] = tuple(filtered["wake_words"])
        filtered.setdefault("config_file", target)
        return cls(**filtered)
