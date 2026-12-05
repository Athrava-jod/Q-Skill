"""Configuration settings for the Voice-Activated Personal Assistant."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AssistantConfig:
    """Runtime configuration for speech, tasks, and assistant behavior."""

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

    # Weather settings
    default_city: str | None = None
    temperature_unit: str = "celsius"  # "celsius" or "fahrenheit"

    # News settings
    news_default_category: str = "general"
    news_headline_count: int = 3

    # Reminder settings
    reminders_file: Path = field(default_factory=lambda: Path("data/reminders.json"))
    reminder_poll_interval: float = 1.0

    # Text-to-Speech (pyttsx3) settings
    tts_enabled: bool = True
    tts_rate: int = 180
    tts_volume: float = 1.0
    tts_voice_index: int | None = None

    # Speech-to-Text (SpeechRecognition + sounddevice) settings
    stt_timeout: float = 5.0
    stt_phrase_time_limit: float = 8.0
    stt_ambient_duration: float = 0.5
    stt_language: str = "en-US"
    mic_device_index: int | None = None

    # Networking
    request_timeout: float = 10.0
