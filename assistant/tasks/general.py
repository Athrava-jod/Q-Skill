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
        "You can ask me to set, list, or cancel reminders—for example, "
        "'remind me to call mom in 15 minutes' or 'list my reminders'. "
        "You can check the weather, like 'what's the weather in Tokyo'. "
        "You can listen to the news, like 'read the news' or 'tech news'. "
        "You can also ask for the current time, today's date, or say 'goodbye' to exit."
    )
