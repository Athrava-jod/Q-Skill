"""Task modules for reminders, timers, notes, weather, news, knowledge, and system control."""

from assistant.tasks.general import get_current_date_text, get_current_time_text, get_help_text
from assistant.tasks.knowledge import KnowledgeError, KnowledgeService, evaluate_math
from assistant.tasks.news import NewsArticle, NewsError, NewsService
from assistant.tasks.notes import Note, NotesManager
from assistant.tasks.reminders import Reminder, ReminderManager, ReminderScheduler, parse_reminder_time
from assistant.tasks.system_control import SystemControl, SystemControlError
from assistant.tasks.timers import Timer, TimerManager, TimerScheduler, format_duration, parse_duration_seconds
from assistant.tasks.weather import ForecastDay, WeatherError, WeatherReport, WeatherService

__all__ = [
    "ForecastDay",
    "KnowledgeError",
    "KnowledgeService",
    "NewsArticle",
    "NewsError",
    "NewsService",
    "Note",
    "NotesManager",
    "Reminder",
    "ReminderManager",
    "ReminderScheduler",
    "SystemControl",
    "SystemControlError",
    "Timer",
    "TimerManager",
    "TimerScheduler",
    "WeatherError",
    "WeatherReport",
    "WeatherService",
    "evaluate_math",
    "format_duration",
    "get_current_date_text",
    "get_current_time_text",
    "get_help_text",
    "parse_duration_seconds",
    "parse_reminder_time",
]
