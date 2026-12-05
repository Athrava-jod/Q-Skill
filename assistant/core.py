"""Core PersonalAssistant coordinator connecting speech, NLU, LLM memory, and all task skills."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime

from assistant.config import AssistantConfig
from assistant.intent import IntentParser, IntentType, split_compound_commands
from assistant.llm import ConversationMemory, LLMClient, LLMError
from assistant.speech import Listener, Speaker, SpeechError, extract_wake_command, play_chime
from assistant.tasks.general import (
    get_current_date_text,
    get_current_time_text,
    get_help_text,
)
from assistant.tasks.knowledge import KnowledgeError, KnowledgeService, evaluate_math
from assistant.tasks.news import NewsError, NewsService
from assistant.tasks.notes import NotesManager
from assistant.tasks.reminders import Reminder, ReminderManager, ReminderScheduler
from assistant.tasks.system_control import SystemControl, SystemControlError
from assistant.tasks.timers import (
    Timer,
    TimerManager,
    TimerScheduler,
    format_duration,
    parse_duration_seconds,
)
from assistant.tasks.weather import WeatherError, WeatherService

logger = logging.getLogger(__name__)


@dataclass
class CommandResult:
    """Result of processing a user command (or compound command)."""

    intent: IntentType
    response: str
    should_exit: bool = False


class PersonalAssistant:
    """Interactive voice-activated personal assistant with full productivity & smart skills."""

    def __init__(
        self,
        config: AssistantConfig | None = None,
        speaker: Speaker | None = None,
        listener: Listener | None = None,
        reminder_manager: ReminderManager | None = None,
        timer_manager: TimerManager | None = None,
        notes_manager: NotesManager | None = None,
        weather_service: WeatherService | None = None,
        news_service: NewsService | None = None,
        knowledge_service: KnowledgeService | None = None,
        system_control: SystemControl | None = None,
        llm_client: LLMClient | None = None,
        intent_parser: IntentParser | None = None,
    ) -> None:
        self.config = config or AssistantConfig()
        self.speaker = speaker or Speaker(
            enabled=self.config.tts_enabled,
            backend=self.config.tts_backend,
            rate=self.config.tts_rate,
            volume=self.config.tts_volume,
            voice_index=self.config.tts_voice_index,
            edge_voice=self.config.edge_voice,
        )
        self.listener = listener or Listener(
            device_index=self.config.mic_device_index,
            language=self.config.stt_language,
            timeout=self.config.stt_timeout,
            phrase_time_limit=self.config.stt_phrase_time_limit,
            ambient_duration=self.config.stt_ambient_duration,
            stt_backend=self.config.stt_backend,
            whisper_model=self.config.whisper_model,
        )
        self.reminders = reminder_manager or ReminderManager(
            storage_path=self.config.reminders_file
        )
        self.timers = timer_manager or TimerManager(
            storage_path=self.config.timers_file
        )
        self.notes = notes_manager or NotesManager(
            storage_path=self.config.notes_file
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
        self.knowledge = knowledge_service or KnowledgeService(
            timeout=self.config.request_timeout
        )
        self.system = system_control or SystemControl()
        self.llm = llm_client or LLMClient(
            provider=self.config.llm_provider,
            model=self.config.llm_model,
            ollama_url=self.config.ollama_url,
            assistant_name=self.config.assistant_name,
            timeout=self.config.request_timeout,
        )
        self.memory = ConversationMemory()
        self.parser = intent_parser or IntentParser()

        self._status = "idle"
        self._state_lock = threading.RLock()
        self._history: list[dict[str, str]] = []

        self._reminder_scheduler = ReminderScheduler(
            manager=self.reminders,
            on_due=self._on_reminder_due,
            poll_interval=self.config.reminder_poll_interval,
        )
        self._timer_scheduler = TimerScheduler(
            manager=self.timers,
            on_due=self._on_timer_due,
            poll_interval=self.config.reminder_poll_interval,
        )

    @property
    def status(self) -> str:
        with self._state_lock:
            return self._status

    def _set_status(self, state: str) -> None:
        with self._state_lock:
            self._status = state

    def _record_history(self, role: str, text: str, intent: str = "") -> None:
        with self._state_lock:
            self._history.append(
                {
                    "role": role,
                    "text": text,
                    "intent": intent,
                    "time": datetime.now().astimezone().strftime("%H:%M:%S"),
                }
            )
            if len(self._history) > 50:
                self._history = self._history[-50:]

    def get_snapshot(self) -> dict:
        """Return a JSON-serializable state snapshot for the web companion UI."""
        with self._state_lock:
            history = list(self._history)
            status = self._status

        active_reminders = [
            {
                "id": r.id,
                "text": r.text,
                "remind_at": r.format_time(),
                "recurrence": r.recurrence,
            }
            for r in self.reminders.list_reminders()
        ]
        active_timers = [
            {
                "id": t.id,
                "label": t.label,
                "remaining_seconds": int(round(t.remaining_seconds())),
                "remaining_text": format_duration(t.remaining_seconds()),
            }
            for t in self.timers.list_timers()
        ]
        notes = [{"id": n.id, "text": n.text} for n in self.notes.list_notes()]
        lists = self.notes.get_all_lists()

        return {
            "assistant_name": self.config.assistant_name,
            "status": status,
            "tts_enabled": self.config.tts_enabled,
            "tts_backend": self.config.tts_backend,
            "stt_backend": self.config.stt_backend,
            "llm_provider": self.llm.resolve_provider() or "none",
            "history": history,
            "reminders": active_reminders,
            "timers": active_timers,
            "notes": notes,
            "lists": lists,
        }

    def _on_reminder_due(self, reminder: Reminder) -> None:
        play_chime("alert", enabled=self.config.chimes_enabled and self.config.tts_enabled)
        msg = f"Reminder: {reminder.text}"
        self._record_history("assistant", msg, "reminder_alert")
        self.speaker.speak(msg, block=True)

    def _on_timer_due(self, timer: Timer) -> None:
        play_chime("alert", enabled=self.config.chimes_enabled and self.config.tts_enabled)
        msg = f"Time's up! Your {timer.label} timer is finished."
        self._record_history("assistant", msg, "timer_alert")
        self.speaker.speak(msg, block=True)

    def handle_command(self, text: str, speak: bool = True) -> CommandResult:
        """Parse and execute a command (including chained compound commands)."""
        clean = text.strip()
        if not clean:
            return CommandResult(IntentType.UNKNOWN, "")

        self._set_status("thinking")
        self._record_history("user", clean)
        self.memory.add_turn("user", clean)

        parts = split_compound_commands(clean)
        responses: list[str] = []
        last_intent = IntentType.UNKNOWN
        should_exit = False

        for part in parts:
            parsed = self.parser.parse(part)
            res = self._dispatch(parsed.intent, parsed.entities, parsed.raw_text)
            last_intent = res.intent
            if res.response:
                responses.append(res.response)
            if res.should_exit:
                should_exit = True
                break

        combined = " ".join(responses).strip()
        if combined:
            self._record_history("assistant", combined, last_intent.value)
            self.memory.add_turn("assistant", combined)

        if speak and combined:
            self._set_status("speaking")
            self.speaker.speak(combined, block=True)

        self._set_status("idle")
        return CommandResult(intent=last_intent, response=combined, should_exit=should_exit)

    def _dispatch(
        self,
        intent: IntentType,
        entities: dict[str, str | int | float | bool],
        raw_text: str,
    ) -> CommandResult:
        if intent == IntentType.STOP_SPEAKING:
            self.speaker.interrupt()
            return CommandResult(intent=intent, response="Okay.")

        if intent == IntentType.EXIT:
            return CommandResult(
                intent=intent,
                response="Goodbye! Have a great day.",
                should_exit=True,
            )

        # Reminders
        if intent == IntentType.SET_REMINDER:
            return self._handle_set_reminder(entities)
        if intent == IntentType.LIST_REMINDERS:
            return self._handle_list_reminders()
        if intent == IntentType.DELETE_REMINDER:
            return self._handle_delete_reminder(entities)
        if intent == IntentType.CLEAR_REMINDERS:
            count = self.reminders.clear_reminders()
            msg = (
                "You have no active reminders to clear."
                if count == 0
                else ("Cleared 1 reminder." if count == 1 else f"Cleared all {count} reminders.")
            )
            return CommandResult(intent=intent, response=msg)
        if intent == IntentType.SNOOZE_REMINDER:
            return self._handle_snooze(entities)

        # Timers
        if intent == IntentType.SET_TIMER:
            return self._handle_set_timer(entities)
        if intent == IntentType.LIST_TIMERS:
            return self._handle_list_timers()
        if intent == IntentType.CANCEL_TIMER:
            return self._handle_cancel_timer(entities)

        # Notes & Lists
        if intent == IntentType.ADD_NOTE:
            return self._handle_add_note(entities)
        if intent == IntentType.LIST_NOTES:
            return self._handle_list_notes()
        if intent == IntentType.DELETE_NOTE:
            return self._handle_delete_note(entities)
        if intent == IntentType.CLEAR_NOTES:
            count = self.notes.clear_notes()
            return CommandResult(
                intent=intent,
                response="You have no notes to clear." if count == 0 else f"Cleared {count} notes.",
            )
        if intent == IntentType.ADD_LIST_ITEM:
            return self._handle_add_list_item(entities)
        if intent == IntentType.VIEW_LIST:
            return self._handle_view_list(entities)
        if intent == IntentType.REMOVE_LIST_ITEM:
            return self._handle_remove_list_item(entities)
        if intent == IntentType.CLEAR_LIST:
            list_name, count = self.notes.clear_list(str(entities.get("list_name", "")))
            return CommandResult(
                intent=intent,
                response=f"Cleared {count} items from your {list_name} list.",
            )

        # Weather & News
        if intent == IntentType.WEATHER:
            return self._handle_weather(entities)
        if intent == IntentType.NEWS:
            return self._handle_news(entities)

        # Knowledge, Math & Conversions
        if intent == IntentType.CALCULATE:
            try:
                return CommandResult(intent=intent, response=evaluate_math(str(entities.get("expr", raw_text))))
            except KnowledgeError as exc:
                return CommandResult(intent=intent, response=str(exc))

        if intent == IntentType.CONVERT:
            try:
                msg = self.knowledge.convert(
                    float(entities["amount"]),
                    str(entities["from_unit"]),
                    str(entities["to_unit"]),
                )
                return CommandResult(intent=intent, response=msg)
            except KnowledgeError as exc:
                return CommandResult(intent=intent, response=str(exc))

        if intent == IntentType.WIKIPEDIA:
            return self._handle_wikipedia(str(entities.get("topic", "")), raw_text)

        # Desktop & System Controls
        if intent == IntentType.OPEN_APP:
            try:
                return CommandResult(intent=intent, response=self.system.open_app(str(entities.get("app", ""))))
            except SystemControlError as exc:
                return CommandResult(intent=intent, response=str(exc))

        if intent == IntentType.WEB_SEARCH:
            try:
                msg = self.system.web_search(
                    str(entities.get("query", "")),
                    engine=str(entities.get("engine", "google")),
                )
                return CommandResult(intent=intent, response=msg)
            except SystemControlError as exc:
                return CommandResult(intent=intent, response=str(exc))

        if intent == IntentType.MEDIA_CONTROL:
            try:
                return CommandResult(
                    intent=intent,
                    response=self.system.media_control(str(entities.get("action", ""))),
                )
            except SystemControlError as exc:
                return CommandResult(intent=intent, response=str(exc))

        if intent == IntentType.SYSTEM_STATUS:
            return CommandResult(intent=intent, response=self.system.get_system_status())

        # General
        if intent == IntentType.TIME:
            return CommandResult(intent=intent, response=get_current_time_text())
        if intent == IntentType.DATE:
            return CommandResult(intent=intent, response=get_current_date_text())
        if intent == IntentType.HELP:
            return CommandResult(intent=intent, response=get_help_text(self.config.assistant_name))
        if intent == IntentType.GREETING:
            return CommandResult(
                intent=intent,
                response=f"Hello! I'm {self.config.assistant_name}. How can I help you?",
            )
        if intent == IntentType.THANKS:
            return CommandResult(intent=intent, response="You're welcome!")

        # LLM Fallback for open-ended queries
        if self.llm.is_available():
            try:
                reply = self.llm.ask(raw_text, memory=self.memory)
                if reply:
                    return CommandResult(intent=IntentType.UNKNOWN, response=reply)
            except LLMError as exc:
                logger.warning("LLM fallback failed: %s", exc)

        return CommandResult(
            intent=IntentType.UNKNOWN,
            response=(
                f"I didn't quite catch how to help with '{raw_text}'. "
                "Say 'help' to hear what I can do."
            ),
        )

    def _handle_set_reminder(self, entities: dict[str, str | int | float | bool]) -> CommandResult:
        task = str(entities.get("task", "")).strip()
        time_expr = str(entities.get("time_expr", "")).strip()
        recurrence = str(entities.get("recurrence", "")).strip() or None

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
            reminder = self.reminders.add_from_text(task, time_expr, recurrence=recurrence)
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
        items = [f"{idx}. {rem.text} at {rem.format_time()}" for idx, rem in enumerate(active, start=1)]
        word = "reminder" if len(active) == 1 else "reminders"
        return CommandResult(
            intent=IntentType.LIST_REMINDERS,
            response=f"You have {len(active)} upcoming {word}: " + "; ".join(items) + ".",
        )

    def _handle_delete_reminder(self, entities: dict[str, str | int | float | bool]) -> CommandResult:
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

    def _handle_snooze(self, entities: dict[str, str | int | float | bool]) -> CommandResult:
        dur_expr = str(entities.get("duration", "10 minutes"))
        seconds = parse_duration_seconds(dur_expr) or 600.0
        minutes = max(0.1, seconds / 60.0)
        snoozed = self.reminders.snooze_last(minutes=minutes)
        if snoozed is None:
            return CommandResult(
                intent=IntentType.SNOOZE_REMINDER,
                response="There is no recently fired reminder to snooze.",
            )
        return CommandResult(
            intent=IntentType.SNOOZE_REMINDER,
            response=f"Snoozed '{snoozed.text}' until {snoozed.format_time()}.",
        )

    def _handle_set_timer(self, entities: dict[str, str | int | float | bool]) -> CommandResult:
        dur_expr = str(entities.get("duration", "")).strip()
        label = str(entities.get("label", "Timer")).strip() or "Timer"
        seconds = parse_duration_seconds(dur_expr) if dur_expr else None
        if seconds is None:
            return CommandResult(
                intent=IntentType.SET_TIMER,
                response="How long should I set the timer for? For example, say 'set a 5 minute timer'.",
            )
        timer = self.timers.add_timer(seconds, label=label)
        return CommandResult(
            intent=IntentType.SET_TIMER,
            response=f"Started a {timer.label.lower()} timer for {format_duration(seconds)}.",
        )

    def _handle_list_timers(self) -> CommandResult:
        active = self.timers.list_timers()
        if not active:
            return CommandResult(intent=IntentType.LIST_TIMERS, response="You have no active timers.")
        parts = [
            f"{idx}. {t.label} with {format_duration(t.remaining_seconds())} remaining"
            for idx, t in enumerate(active, start=1)
        ]
        return CommandResult(intent=IntentType.LIST_TIMERS, response="Active timers: " + "; ".join(parts) + ".")

    def _handle_cancel_timer(self, entities: dict[str, str | int | float | bool]) -> CommandResult:
        identifier = str(entities.get("identifier", "1")).strip()
        if identifier == "all":
            count = self.timers.clear_timers()
            return CommandResult(
                intent=IntentType.CANCEL_TIMER,
                response="No active timers to cancel." if count == 0 else f"Canceled {count} timers.",
            )
        removed = self.timers.cancel_timer(identifier)
        if removed is None:
            return CommandResult(
                intent=IntentType.CANCEL_TIMER,
                response="I couldn't find an active timer to cancel.",
            )
        return CommandResult(
            intent=IntentType.CANCEL_TIMER,
            response=f"Canceled your {removed.label.lower()} timer.",
        )

    def _handle_add_note(self, entities: dict[str, str | int | float | bool]) -> CommandResult:
        text = str(entities.get("text", "")).strip()
        if not text:
            return CommandResult(intent=IntentType.ADD_NOTE, response="What should I write in the note?")
        note = self.notes.add_note(text)
        return CommandResult(intent=IntentType.ADD_NOTE, response=f"Saved note: {note.text}.")

    def _handle_list_notes(self) -> CommandResult:
        items = self.notes.list_notes()
        if not items:
            return CommandResult(intent=IntentType.LIST_NOTES, response="You have no saved notes.")
        formatted = "; ".join(f"{idx}. {n.text}" for idx, n in enumerate(items, start=1))
        return CommandResult(intent=IntentType.LIST_NOTES, response=f"Your notes: {formatted}.")

    def _handle_delete_note(self, entities: dict[str, str | int | float | bool]) -> CommandResult:
        identifier = str(entities.get("identifier", "")).strip()
        removed = self.notes.delete_note(identifier)
        if removed is None:
            return CommandResult(
                intent=IntentType.DELETE_NOTE,
                response=f"I couldn't find a note matching '{identifier}'.",
            )
        return CommandResult(intent=IntentType.DELETE_NOTE, response=f"Deleted note: {removed.text}.")

    def _handle_add_list_item(self, entities: dict[str, str | int | float | bool]) -> CommandResult:
        list_name = str(entities.get("list_name", "shopping"))
        raw_items = str(entities.get("items", ""))
        try:
            key, added = self.notes.add_to_list(list_name, raw_items)
            self.memory.last_list_name = key
            return CommandResult(
                intent=IntentType.ADD_LIST_ITEM,
                response=f"Added {', '.join(added)} to your {key} list.",
            )
        except ValueError as exc:
            return CommandResult(intent=IntentType.ADD_LIST_ITEM, response=str(exc))

    def _handle_view_list(self, entities: dict[str, str | int | float | bool]) -> CommandResult:
        list_name = str(entities.get("list_name") or self.memory.last_list_name or "shopping")
        key, items = self.notes.get_list(list_name)
        self.memory.last_list_name = key
        if not items:
            return CommandResult(intent=IntentType.VIEW_LIST, response=f"Your {key} list is empty.")
        return CommandResult(
            intent=IntentType.VIEW_LIST,
            response=f"On your {key} list: {', '.join(items)}.",
        )

    def _handle_remove_list_item(self, entities: dict[str, str | int | float | bool]) -> CommandResult:
        list_name = str(entities.get("list_name", "shopping"))
        item = str(entities.get("item", ""))
        key, removed = self.notes.remove_from_list(list_name, item)
        if removed is None:
            return CommandResult(
                intent=IntentType.REMOVE_LIST_ITEM,
                response=f"I couldn't find '{item}' on your {key} list.",
            )
        return CommandResult(
            intent=IntentType.REMOVE_LIST_ITEM,
            response=f"Removed {removed} from your {key} list.",
        )

    def _handle_weather(self, entities: dict[str, str | int | float | bool]) -> CommandResult:
        city = str(entities.get("city", "")).strip() or self.memory.last_city
        days_ahead = int(entities.get("days_ahead", 0))
        include_forecast = bool(entities.get("include_forecast", False))
        try:
            report = self.weather.get_weather(
                city=city,
                days_ahead=days_ahead,
                include_forecast=include_forecast,
            )
            self.memory.last_city = report.location.split(",")[0].strip()
            return CommandResult(intent=IntentType.WEATHER, response=report.to_speech())
        except WeatherError as exc:
            return CommandResult(intent=IntentType.WEATHER, response=str(exc))

    def _handle_news(self, entities: dict[str, str | int | float | bool]) -> CommandResult:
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
            if category:
                self.memory.last_news_category = category
            return CommandResult(
                intent=IntentType.NEWS,
                response=self.news.format_briefing(label, articles),
            )
        except NewsError as exc:
            return CommandResult(intent=IntentType.NEWS, response=str(exc))

    def _handle_wikipedia(self, topic: str, raw_text: str) -> CommandResult:
        if self.llm.is_available():
            try:
                reply = self.llm.ask(raw_text, memory=self.memory)
                if reply:
                    return CommandResult(intent=IntentType.WIKIPEDIA, response=reply)
            except LLMError:
                pass
        try:
            return CommandResult(
                intent=IntentType.WIKIPEDIA,
                response=self.knowledge.lookup_wikipedia(topic),
            )
        except KnowledgeError as exc:
            return CommandResult(intent=IntentType.WIKIPEDIA, response=str(exc))

    def start_background_services(self) -> None:
        """Start background reminder and timer schedulers."""
        self._reminder_scheduler.start()
        self._timer_scheduler.start()

    def shutdown(self) -> None:
        """Stop background schedulers and TTS worker cleanly."""
        self._reminder_scheduler.stop()
        self._timer_scheduler.stop()
        self.speaker.stop()

    def run_voice_loop(self) -> None:
        """Run hands-free voice loop with wake word, chimes, and follow-up window."""
        self.start_background_services()
        wake_hint = (
            f"Say '{self.config.assistant_name}' followed by a command."
            if self.config.require_wake_word
            else "I'm listening for your commands."
        )
        self.speaker.speak(f"{self.config.assistant_name} is ready. {wake_hint}", block=True)

        conversation_deadline = 0.0

        try:
            while True:
                self._set_status("listening")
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
                in_follow_up = time.monotonic() < conversation_deadline

                if self.config.require_wake_word:
                    matched, remainder = extract_wake_command(heard, self.config.wake_words)
                    if matched:
                        play_chime("wake", enabled=self.config.chimes_enabled)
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
                    elif not in_follow_up:
                        continue

                result = self.handle_command(command_text, speak=True)
                if result.should_exit:
                    break
                conversation_deadline = (
                    time.monotonic() + self.config.conversation_window_seconds
                )
        except KeyboardInterrupt:
            self.speaker.speak("Stopping assistant. Goodbye!", block=True)
        finally:
            self._set_status("idle")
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
                    play_chime("ready", enabled=self.config.chimes_enabled)
                    self._set_status("listening")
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
            self._set_status("idle")
            self.shutdown()
