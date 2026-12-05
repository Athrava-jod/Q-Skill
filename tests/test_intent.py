"""Unit tests for natural-language intent parsing."""

from assistant.intent import IntentParser, IntentType


def test_reminder_intents():
    parser = IntentParser()

    r1 = parser.parse("Remind me to call mom in 15 minutes")
    assert r1.intent == IntentType.SET_REMINDER
    assert r1.entities["task"] == "call mom"
    assert r1.entities["time_expr"] == "in 15 minutes"

    r2 = parser.parse("Set a reminder for tomorrow at 9 am to submit the report")
    assert r2.intent == IntentType.SET_REMINDER
    assert r2.entities["task"] == "submit the report"
    assert "tomorrow" in str(r2.entities["time_expr"]).lower()

    r3 = parser.parse("Remind me at 6:30 pm to take medicine")
    assert r3.intent == IntentType.SET_REMINDER
    assert r3.entities["task"] == "take medicine"
    assert "6:30 pm" in str(r3.entities["time_expr"]).lower()

    assert parser.parse("What are my reminders?").intent == IntentType.LIST_REMINDERS
    assert parser.parse("Show reminders").intent == IntentType.LIST_REMINDERS

    d1 = parser.parse("Cancel reminder 2")
    assert d1.intent == IntentType.DELETE_REMINDER
    assert d1.entities["identifier"] == "2"

    d2 = parser.parse("Delete my last reminder")
    assert d2.intent == IntentType.DELETE_REMINDER
    assert d2.entities["identifier"] == "last"

    assert parser.parse("Clear all reminders").intent == IntentType.CLEAR_REMINDERS


def test_weather_intents():
    parser = IntentParser()

    w1 = parser.parse("What's the weather in Tokyo?")
    assert w1.intent == IntentType.WEATHER
    assert w1.entities["city"] == "Tokyo"

    w2 = parser.parse("Check the weather for San Francisco today")
    assert w2.intent == IntentType.WEATHER
    assert w2.entities["city"] == "San Francisco"

    w3 = parser.parse("How is the weather?")
    assert w3.intent == IntentType.WEATHER
    assert "city" not in w3.entities


def test_news_intents():
    parser = IntentParser()

    n1 = parser.parse("Read the news")
    assert n1.intent == IntentType.NEWS

    n2 = parser.parse("Give me 5 technology news headlines")
    assert n2.intent == IntentType.NEWS
    assert n2.entities["category"] == "technology"
    assert n2.entities["count"] == 5

    n3 = parser.parse("Read news about artificial intelligence")
    assert n3.intent == IntentType.NEWS
    assert n3.entities["topic"] == "artificial intelligence"


def test_general_and_exit_intents():
    parser = IntentParser()

    assert parser.parse("What time is it?").intent == IntentType.TIME
    assert parser.parse("What's today's date?").intent == IntentType.DATE
    assert parser.parse("What can you do?").intent == IntentType.HELP
    assert parser.parse("Hello").intent == IntentType.GREETING
    assert parser.parse("Thank you").intent == IntentType.THANKS
    assert parser.parse("Goodbye").intent == IntentType.EXIT
    assert parser.parse("blargle flargle").intent == IntentType.UNKNOWN
