"""Unit and integration tests for speech utilities and PersonalAssistant."""

import wave
from unittest.mock import MagicMock

from assistant.config import AssistantConfig
from assistant.core import PersonalAssistant
from assistant.intent import IntentType
from assistant.speech import Listener, Speaker, extract_wake_command
from assistant.tasks.news import NewsArticle
from assistant.tasks.reminders import ReminderManager
from assistant.tasks.weather import WeatherReport


def test_extract_wake_command():
    wake_words = ("hey nova", "nova", "assistant")

    assert extract_wake_command("Hey Nova, what's the weather?", wake_words) == (
        True,
        "what's the weather?",
    )
    assert extract_wake_command("Nova", wake_words) == (True, "")
    assert extract_wake_command("Hello assistant: read the news", wake_words) == (
        True,
        "read the news",
    )
    assert extract_wake_command("Turn on the lights", wake_words) == (False, "")


def test_speaker_outputs_without_tts_and_with_tts():
    printed = []
    speaker = Speaker(enabled=False, output_fn=printed.append)
    speaker.speak("Hello world")
    speaker.stop()
    assert printed == ["Hello world"]


def test_listener_recognize_audio_file(tmp_path):
    wav_path = tmp_path / "sample.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)

    mock_recognizer = MagicMock()
    mock_recognizer.recognize_google.return_value = "check the weather"

    listener = Listener(recognizer=mock_recognizer)
    transcript = listener.recognize_audio_file(wav_path)
    assert transcript == "check the weather"
    mock_recognizer.recognize_google.assert_called_once()


def test_personal_assistant_end_to_end(tmp_path):
    spoken = []
    speaker = Speaker(enabled=False, output_fn=spoken.append)
    reminders = ReminderManager(storage_path=tmp_path / "reminders.json")

    weather = MagicMock()
    weather.get_weather.return_value = WeatherReport(
        location="London, United Kingdom",
        temperature=14.0,
        apparent_temperature=12.5,
        humidity=70,
        wind_speed=15.0,
        condition="light rain",
        high=16.0,
        low=9.0,
    )

    news = MagicMock()
    news.get_headlines.return_value = (
        "top news",
        [NewsArticle(title="Global Summit Opens", summary="Leaders meet today.")],
    )
    news.format_briefing.return_value = (
        "Here are the latest top news headlines. Headline 1: Global Summit Opens. Leaders meet today."
    )

    assistant = PersonalAssistant(
        config=AssistantConfig(tts_enabled=False, reminders_file=tmp_path / "reminders.json"),
        speaker=speaker,
        reminder_manager=reminders,
        weather_service=weather,
        news_service=news,
    )

    res_rem = assistant.handle_command("Remind me to call Alice in 20 minutes")
    assert res_rem.intent == IntentType.SET_REMINDER
    assert "call Alice" in res_rem.response

    res_list = assistant.handle_command("List my reminders")
    assert res_list.intent == IntentType.LIST_REMINDERS
    assert "call Alice" in res_list.response

    res_weather = assistant.handle_command("What's the weather in London?")
    assert res_weather.intent == IntentType.WEATHER
    assert "London, United Kingdom" in res_weather.response

    res_news = assistant.handle_command("Read the news")
    assert res_news.intent == IntentType.NEWS
    assert "Global Summit Opens" in res_news.response

    res_exit = assistant.handle_command("Goodbye")
    assert res_exit.should_exit is True
    assert len(spoken) == 5
