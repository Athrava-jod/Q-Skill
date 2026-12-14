"""Tests for notes, lists, knowledge/math/conversions, forecasts, LLM, system control, config, and web UI."""

from unittest.mock import MagicMock

import requests

from assistant.config import AssistantConfig
from assistant.core import PersonalAssistant
from assistant.intent import IntentType
from assistant.llm import ConversationMemory, LLMClient
from assistant.speech import Speaker
from assistant.tasks.knowledge import KnowledgeService, evaluate_math
from assistant.tasks.notes import NotesManager
from assistant.tasks.system_control import SystemControl
from assistant.tasks.weather import ForecastDay, WeatherReport
from assistant.web import WebDashboardServer


def _mock_response(json_data=None, status_code: int = 200):
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.json.return_value = json_data
    resp.raise_for_status.return_value = None
    return resp


def test_notes_and_lists_manager(tmp_path):
    mgr = NotesManager(storage_path=tmp_path / "notes.json")
    n1 = mgr.add_note("Pick up dry cleaning")
    assert len(mgr.list_notes()) == 1
    assert mgr.delete_note(n1.id) is not None

    name, added = mgr.add_to_list("shopping", "milk, eggs and bread")
    assert name == "shopping"
    assert added == ["milk", "eggs", "bread"]

    # Reload from disk
    mgr2 = NotesManager(storage_path=tmp_path / "notes.json")
    _, items = mgr2.get_list("shopping")
    assert items == ["milk", "eggs", "bread"]
    _, removed = mgr2.remove_from_list("shopping", "eggs")
    assert removed == "eggs"


def test_math_and_knowledge_service():
    assert evaluate_math("What is 25 times 48?") == "The answer is 1200."
    assert evaluate_math("15 percent of 200") == "15 percent of 200 is 30."
    assert evaluate_math("square root of 144") == "The answer is 12."

    session = MagicMock(spec=requests.Session)
    ks = KnowledgeService(session=session)
    assert "62.1371 miles" in ks.convert(100, "kilometers", "miles")
    assert "212 degrees fahrenheit" in ks.convert(100, "celsius", "fahrenheit")

    session.get.return_value = _mock_response({"rates": {"EUR": 92.5}})
    assert "92.5 EUR" in ks.convert(100, "USD", "EUR")

    session.get.return_value = _mock_response(
        {"extract": "Ada Lovelace was an English mathematician. She is often regarded as the first programmer."}
    )
    assert "English mathematician" in ks.lookup_wikipedia("Ada Lovelace")


def test_llm_client_and_memory(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    session = MagicMock(spec=requests.Session)
    session.post.return_value = _mock_response(
        {"candidates": [{"content": {"parts": [{"text": "The sky appears blue due to Rayleigh scattering."}]}}]}
    )

    client = LLMClient(provider="gemini", session=session)
    mem = ConversationMemory()
    mem.add_turn("user", "Why is the sky blue?")
    reply = client.ask("Explain briefly", memory=mem)
    assert "Rayleigh scattering" in reply


def test_system_control_status_and_web_search(monkeypatch):
    sc = SystemControl()
    status = sc.get_system_status()
    assert "CPU usage" in status and "Memory usage" in status

    opened = []
    monkeypatch.setattr("assistant.tasks.system_control.webbrowser.open", opened.append)
    msg = sc.web_search("python speech recognition", engine="youtube")
    assert "YouTube" in msg
    assert "youtube.com" in opened[0]


def test_config_save_and_load(tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg = AssistantConfig(
        config_file=cfg_path,
        default_city="Seattle",
        stt_backend="whisper",
        tts_backend="edge",
    )
    cfg.save()
    loaded = AssistantConfig.load(cfg_path)
    assert loaded.default_city == "Seattle"
    assert loaded.stt_backend == "whisper"
    assert loaded.tts_backend == "edge"


def test_compound_commands_context_memory_and_web_dashboard(tmp_path):
    speaker = Speaker(enabled=False, output_fn=lambda _: None)
    weather = MagicMock()
    weather.get_weather.return_value = WeatherReport(
        location="London, United Kingdom",
        temperature=12.0,
        apparent_temperature=10.0,
        humidity=75,
        wind_speed=14.0,
        condition="light rain",
        high=14.0,
        low=8.0,
        forecast=[
            ForecastDay("2026-12-05", "light rain", 14.0, 8.0, 60),
            ForecastDay("2026-12-06", "partly cloudy", 15.0, 9.0, 20),
        ],
    )

    cfg = AssistantConfig(
        tts_enabled=False,
        reminders_file=tmp_path / "reminders.json",
        timers_file=tmp_path / "timers.json",
        notes_file=tmp_path / "notes.json",
        llm_provider="none",
    )
    assistant = PersonalAssistant(config=cfg, speaker=speaker, weather_service=weather)

    # Compound command: weather + timer
    res = assistant.handle_command("Check the weather in London and set a 5 minute timer")
    assert "London, United Kingdom" in res.response
    assert "5 minutes" in res.response

    # Follow-up uses remembered city ("London")
    assistant.handle_command("How about tomorrow?")
    weather.get_weather.assert_called_with(city="London", days_ahead=1, include_forecast=False)

    # Web dashboard API integration test
    server = WebDashboardServer(assistant, host="127.0.0.1", port=0)
    base_url = server.start(background=True)
    try:
        html_resp = requests.get(base_url + "/", timeout=5)
        assert html_resp.status_code == 200
        assert "Nova Assistant" in html_resp.text

        cmd_resp = requests.post(
            base_url + "/api/command",
            json={"text": "Add coffee to my shopping list", "speak": False},
            timeout=5,
        )
        assert cmd_resp.status_code == 200
        data = cmd_resp.json()
        assert data["intent"] == IntentType.ADD_LIST_ITEM.value
        assert "coffee" in data["state"]["lists"]["shopping"]
    finally:
        server.stop()
        assistant.shutdown()
