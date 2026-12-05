"""General conversational utilities: current time, date, and help."""

from __future__ import annotations

from datetime import datetime


def get_current_time_text(now: datetime | None = None) -> str:
    """Return a spoken description of the current local time."""
    current = now or datetime.now().astimezone()
    formatted = current.strftime("%I:%M %p").lstrip("0")
    return f"It is currently {formatted}."


def get_current_date_text(now: datetime | None = None) -> str:
    """Return a spoken description of today's date."""
    current = now or datetime.now().astimezone()
    formatted = current.strftime("%A, %B %d, %Y").replace(" 0", " ")
    return f"Today is {formatted}."


def get_help_text(assistant_name: str = "Nova") -> str:
    """Return a summary of supported voice commands."""
    return (
        f"I am {assistant_name}, your voice personal assistant. "
        "I can set one-time or recurring reminders, snooze alerts, and run countdown timers. "
        "I can check current weather and 5-day forecasts, read news headlines by category or topic, "
        "manage notes and shopping lists, do math and unit or currency conversions, look up Wikipedia, "
        "and control desktop apps, web search, media playback, or system status. "
        "You can also chain commands like 'check the weather in Tokyo and set a 5 minute timer'."
    )
