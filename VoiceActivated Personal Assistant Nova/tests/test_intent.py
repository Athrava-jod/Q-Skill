"""Unit tests for natural-language intent parsing and compound command splitting."""

from assistant.intent import IntentParser, IntentType, split_compound_commands


def test_reminder_and_snooze_intents():
    parser = IntentParser()

    r1 = parser.parse("Remind me to call mom in 15 minutes")
    assert r1.intent == IntentType.SET_REMINDER
    assert r1.entities["task"] == "call mom"
    assert r1.entities["time_expr"] == "in 15 minutes"

    r2 = parser.parse("Set a recurring daily reminder to stretch at 9 am")
    assert r2.intent == IntentType.SET_REMINDER
    assert r2.entities["task"] == "stretch"
    assert r2.entities["recurrence"] == "daily"

    snooze = parser.parse("Snooze that reminder for 5 minutes")
    assert snooze.intent == IntentType.SNOOZE_REMINDER
    assert snooze.entities["duration"] == "5 minutes"

    assert parser.parse("What are my reminders?").intent == IntentType.LIST_REMINDERS
    assert parser.parse("Cancel reminder 2").intent == IntentType.DELETE_REMINDER
    assert parser.parse("Clear all reminders").intent == IntentType.CLEAR_REMINDERS


def test_timer_intents():
    parser = IntentParser()

    t1 = parser.parse("Set a pasta timer for 8 minutes")
    assert t1.intent == IntentType.SET_TIMER
    assert t1.entities["duration"] == "8 minutes"
    assert t1.entities["label"] == "Pasta"

    assert parser.parse("List my timers").intent == IntentType.LIST_TIMERS
    c1 = parser.parse("Cancel my timer")
    assert c1.intent == IntentType.CANCEL_TIMER


def test_notes_and_list_intents():
    parser = IntentParser()

    n1 = parser.parse("Take a note: submit tax forms by Friday")
    assert n1.intent == IntentType.ADD_NOTE
    assert n1.entities["text"] == "submit tax forms by Friday"

    assert parser.parse("Read my notes").intent == IntentType.LIST_NOTES
    assert parser.parse("Delete note 1").intent == IntentType.DELETE_NOTE

    l1 = parser.parse("Add milk and eggs to my shopping list")
    assert l1.intent == IntentType.ADD_LIST_ITEM
    assert l1.entities["items"] == "milk and eggs"
    assert l1.entities["list_name"] == "shopping"

    l2 = parser.parse("What's on my shopping list?")
    assert l2.intent == IntentType.VIEW_LIST
    assert l2.entities["list_name"] == "shopping"

    l3 = parser.parse("Remove milk from my shopping list")
    assert l3.intent == IntentType.REMOVE_LIST_ITEM
    assert l3.entities["item"] == "milk"


def test_weather_news_knowledge_and_system_intents():
    parser = IntentParser()

    w1 = parser.parse("What's the weather in Tokyo tomorrow?")
    assert w1.intent == IntentType.WEATHER
    assert w1.entities["city"] == "Tokyo"
    assert w1.entities["days_ahead"] == 1

    w2 = parser.parse("Give me the 5 day forecast for London")
    assert w2.intent == IntentType.WEATHER
    assert w2.entities["city"] == "London"
    assert w2.entities["include_forecast"] is True

    n1 = parser.parse("Give me 5 technology news headlines")
    assert n1.intent == IntentType.NEWS
    assert n1.entities["category"] == "technology"
    assert n1.entities["count"] == 5

    c1 = parser.parse("Convert 100 kilometers to miles")
    assert c1.intent == IntentType.CONVERT
    assert c1.entities["amount"] == 100.0
    assert c1.entities["from_unit"] == "kilometers"
    assert c1.entities["to_unit"] == "miles"

    m1 = parser.parse("What is 25 times 48?")
    assert m1.intent == IntentType.CALCULATE

    wiki = parser.parse("Who is Ada Lovelace?")
    assert wiki.intent == IntentType.WIKIPEDIA
    assert wiki.entities["topic"] == "ada lovelace"

    assert parser.parse("Open Notepad").intent == IntentType.OPEN_APP
    assert parser.parse("Search YouTube for lo-fi beats").intent == IntentType.WEB_SEARCH
    assert parser.parse("Turn up the volume").intent == IntentType.MEDIA_CONTROL
    assert parser.parse("Check system status").intent == IntentType.SYSTEM_STATUS
    assert parser.parse("Stop talking").intent == IntentType.STOP_SPEAKING


def test_compound_command_splitting():
    parts = split_compound_commands(
        "Check the weather in Tokyo and remind me to pack an umbrella in 10 minutes"
    )
    assert parts == [
        "Check the weather in Tokyo",
        "remind me to pack an umbrella in 10 minutes",
    ]

    # Should NOT split item lists like "milk and eggs"
    single = split_compound_commands("Add milk and eggs to my shopping list")
    assert single == ["Add milk and eggs to my shopping list"]
