"""Core PersonalAssistant coordinator connecting speech, intent parsing, and tasks."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from assistant.config import AssistantConfig
from assistant.intent import IntentParser, IntentType
from assistant.speech import Listener, Speaker, SpeechError, extract_wake_command
from assistant.tasks.general import (
    get_current_date_text,
    get_current_time_text,
    get_help_text,
)
from assistant.tasks.news import NewsError, NewsService
from assistant.tasks.reminders import Reminder, ReminderManager, ReminderScheduler
from assistant.tasks.weather import WeatherError, WeatherService

logger = logging.getLogger(__name__)


@dataclass
class CommandResult:
    """Result of processing a single user command."""

    intent: IntentType
    response: str
    should_exit: bool = False


class PersonalAssistant:
    """Interactive voice-activated personal assistant."""

    def __init__(
        self,
        config: AssistantConfig | None = None,
        speaker: Speaker | None = None,
        listener: Listener | None = None,
        reminder_manager: ReminderManager | None = None,
        weather_service: WeatherService | None = None,
        news_service: NewsService | None = None,
        intent_parser: IntentParser | None = None,
    ) -> None:
        self.config = config or AssistantConfig()
        self.speaker = speaker or Speaker(
            enabled=self.config.tts_enabled,
            rate=self.config.tts_rate,
            volume=self.config.tts_volume,
            voice_index=self.config.tts_voice_index,
        )
        self.listener = listener or Listener(
            device_index=self.config.mic_device_index,
            language=self.config.stt_language,
            timeout=self.config.stt_timeout,
            phrase_time_limit=self.config.stt_phrase_time_limit,
            ambient_duration=self.config.stt_ambient_duration,
        )
        self.reminders = reminder_manager or ReminderManager(
            storage_path=self.config.reminders_file
        )
        self.weather = weather_service or WeatherService(
            default_city=self.config.default_city,
            unit=self.config.temperature_unit,
            timeout=self.config.request_timeout,
        )
        self.news = news_service or NewsService(
            default_category=self.config.news_default_category,
            default_count=self.config.news_headline_count,
            timeout=self.config.request_timeout,
        )
        self.parser = intent_parser or IntentParser()
        self._scheduler = ReminderScheduler(
            manager=self.reminders,
            on_due=self._on_reminder_due,
            poll_interval=self.config.reminder_poll_interval,
        )

    def _on_reminder_due(self, reminder: Reminder) -> None:
        self.speaker.speak(f"Reminder: {reminder.text}", block=True)

    def handle_command(self, text: str, speak: bool = True) -> CommandResult:
        """Parse and execute a single natural-language command."""
        parsed = self.parser.parse(text)
        result = self._dispatch(parsed.intent, parsed.entities, parsed.raw_text)
        if speak and result.response:
            self.speaker.speak(result.response, block=True)
        return result

    def _dispatch(
        self,
        intent: IntentType,
        entities: dict[str, str | int],
        raw_text: str,
    ) -> CommandResult:
        if intent == IntentType.EXIT:
            return CommandResult(
                intent=intent,
                response="Goodbye! Have a great day.",
                should_exit=True,
            )

        if intent == IntentType.SET_REMINDER:
            return self._handle_set_reminder(entities)

        if intent == IntentType.LIST_REMINDERS:
            return self._handle_list_reminders()

        if intent == IntentType.DELETE_REMINDER:
            return self._handle_delete_reminder(entities)

        if intent == IntentType.CLEAR_REMINDERS:
            count = self.reminders.clear_reminders()
            if count == 0:
                msg = "You have no active reminders to clear."
            elif count == 1:
                msg = "Cleared 1 reminder."
            else:
                msg = f"Cleared all {count} reminders."
            return CommandResult(intent=intent, response=msg)

        if intent == IntentType.WEATHER:
            return self._handle_weather(entities)

        if intent == IntentType.NEWS:
            return self._handle_news(entities)

        if intent == IntentType.TIME:
            return CommandResult(intent=intent, response=get_current_time_text())

        if intent == IntentType.DATE:
            return CommandResult(intent=intent, response=get_current_date_text())

        if intent == IntentType.HELP:
            return CommandResult(
                intent=intent,
                response=get_help_text(self.config.assistant_name),
            )

        if intent == IntentType.GREETING:
            return CommandResult(
                intent=intent,
                response=f"Hello! I'm {self.config.assistant_name}. How can I help you?",
            )

        if intent == IntentType.THANKS:
            return CommandResult(intent=intent, response="You're welcome!")

        return CommandResult(
            intent=IntentType.UNKNOWN,
            response=(
                f"I didn't quite catch how to help with '{raw_text}'. "
                "Say 'help' to hear what I can do."
            ),
        )

    def _handle_set_reminder(self, entities: dict[str, str | int]) -> CommandResult:
        task = str(entities.get("task", "")).strip()
        time_expr = str(entities.get("time_expr", "")).strip()

        if not task:
            return CommandResult(
                intent=IntentType.SET_REMINDER,
                response="What would you like me to remind you about? Try: remind me to stretch in 15 minutes.",
            )
        if not time_expr:
            return CommandResult(
                intent=IntentType.SET_REMINDER,
                response=f"When should I remind you to {task}? For example, say 'in 10 minutes' or 'at 5 PM'.",
            )

        try:
            reminder = self.reminders.add_from_text(task, time_expr)
            return CommandResult(
                intent=IntentType.SET_REMINDER,
                response=f"Okay, I'll remind you to {reminder.text} at {reminder.format_time()}.",
            )
        except ValueError as exc:
            return CommandResult(intent=IntentType.SET_REMINDER, response=str(exc))

    def _handle_list_reminders(self) -> CommandResult:
        active = self.reminders.list_reminders()
        if not active:
            return CommandResult(
                intent=IntentType.LIST_REMINDERS,
                response="You have no upcoming reminders.",
            )
        items = [
            f"{idx}. {rem.text} at {rem.format_time()}"
            for idx, rem in enumerate(active, start=1)
        ]
        count_word = "reminder" if len(active) == 1 else "reminders"
        return CommandResult(
            intent=IntentType.LIST_REMINDERS,
            response=f"You have {len(active)} upcoming {count_word}: " + "; ".join(items) + ".",
        )

    def _handle_delete_reminder(self, entities: dict[str, str | int]) -> CommandResult:
        identifier = str(entities.get("identifier", "")).strip()
        if not identifier:
            return CommandResult(
                intent=IntentType.DELETE_REMINDER,
                response="Which reminder would you like me to cancel? Say the number or description.",
            )
        removed = self.reminders.delete_reminder(identifier)
        if removed is None:
            return CommandResult(
                intent=IntentType.DELETE_REMINDER,
                response=f"I couldn't find an active reminder matching '{identifier}'.",
            )
        return CommandResult(
            intent=IntentType.DELETE_REMINDER,
            response=f"Canceled your reminder to {removed.text}.",
        )

    def _handle_weather(self, entities: dict[str, str | int]) -> CommandResult:
        city = str(entities.get("city", "")).strip() or None
        try:
            report = self.weather.get_weather(city=city)
            return CommandResult(intent=IntentType.WEATHER, response=report.to_speech())
        except WeatherError as exc:
            return CommandResult(intent=IntentType.WEATHER, response=str(exc))

    def _handle_news(self, entities: dict[str, str | int]) -> CommandResult:
        category = str(entities.get("category", "")).strip() or None
        topic = str(entities.get("topic", "")).strip() or None
        count_val = entities.get("count")
        limit = int(count_val) if isinstance(count_val, int) else None
        try:
            label, articles = self.news.get_headlines(
                category=category,
                topic=topic,
                limit=limit,
            )
            return CommandResult(
                intent=IntentType.NEWS,
                response=self.news.format_briefing(label, articles),
            )
        except NewsError as exc:
            return CommandResult(intent=IntentType.NEWS, response=str(exc))

    def start_background_services(self) -> None:
        """Start the background reminder scheduler."""
        self._scheduler.start()

    def shutdown(self) -> None:
        """Stop background reminder polling and TTS worker."""
        self._scheduler.stop()
        self.speaker.stop()

    def run_voice_loop(self) -> None:
        """Run the interactive hands-free voice-activated assistant loop."""
        self.start_background_services()
        wake_hint = (
            f"Say '{self.config.assistant_name}' followed by a command."
            if self.config.require_wake_word
            else "I'm listening for your commands."
        )
        self.speaker.speak(
            f"{self.config.assistant_name} is ready. {wake_hint}",
            block=True,
        )

        try:
            while True:
                try:
                    heard = self.listener.listen_once()
                except SpeechError as exc:
                    logger.warning("Speech error: %s", exc)
                    self.speaker.speak(
                        "Sorry, I had trouble reaching the speech recognition service.",
                        block=True,
                    )
                    continue

                if not heard:
                    continue

                print(f"You (voice): {heard}")
                command_text = heard

                if self.config.require_wake_word:
                    matched, remainder = extract_wake_command(
                        heard, self.config.wake_words
                    )
                    if not matched:
                        continue
                    if not remainder:
                        self.speaker.speak("Yes, I'm listening.", block=True)
                        try:
                            follow_up = self.listener.listen_once()
                        except SpeechError:
                            continue
                        if not follow_up:
                            self.speaker.speak("I didn't hear a command.", block=True)
                            continue
                        print(f"You (voice): {follow_up}")
                        command_text = follow_up
                    else:
                        command_text = remainder

                result = self.handle_command(command_text, speak=True)
                if result.should_exit:
                    break
        except KeyboardInterrupt:
            self.speaker.speak("Stopping assistant. Goodbye!", block=True)
        finally:
            self.shutdown()

    def run_text_loop(self) -> None:
        """Run an interactive text prompt loop (with optional spoken TTS output)."""
        self.start_background_services()
        self.speaker.speak(
            f"{self.config.assistant_name} is ready in text mode. Type 'help' or 'exit'.",
            block=True,
        )
        try:
            while True:
                try:
                    user_input = input("You: ").strip()
                except EOFError:
                    break
                if not user_input:
                    continue
                result = self.handle_command(user_input, speak=True)
                if result.should_exit:
                    break
        except KeyboardInterrupt:
            self.speaker.speak("Goodbye!", block=True)
        finally:
            self.shutdown()

    def run_hybrid_loop(self) -> None:
        """Run an interactive loop: type a command or press Enter to speak via microphone."""
        self.start_background_services()
        self.speaker.speak(
            f"{self.config.assistant_name} is ready. Type a command or press Enter to speak.",
            block=True,
        )
        try:
            while True:
                try:
                    typed = input("You (type or press Enter to speak): ").strip()
                except EOFError:
                    break

                if typed:
                    command_text = typed
                else:
                    print("Listening...")
                    try:
                        heard = self.listener.listen_once()
                    except SpeechError as exc:
                        self.speaker.speak(str(exc), block=True)
                        continue
                    if not heard:
                        self.speaker.speak("I didn't hear anything.", block=True)
                        continue
                    print(f"You (voice): {heard}")
                    _, remainder = extract_wake_command(heard, self.config.wake_words)
                    command_text = remainder or heard

                result = self.handle_command(command_text, speak=True)
                if result.should_exit:
                    break
        except KeyboardInterrupt:
            self.speaker.speak("Goodbye!", block=True)
        finally:
            self.shutdown()
