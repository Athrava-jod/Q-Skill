# Voice-Activated Personal Assistant (Nova)

An interactive, voice-activated Python personal assistant combining speech recognition (`SpeechRecognition` / offline `faster-whisper` + `sounddevice`), text-to-speech (`pyttsx3` / neural `edge-tts`), audio earcon chimes, optional LLM reasoning, and a live web companion dashboard.

## Capabilities
- **Reminders & Snooze**: One-time and recurring (`daily`, `weekdays`, `weekly`, `hourly`) natural-language reminders, JSON persistence, and voice snooze (*"Snooze that for 10 minutes"*).
- **Countdown Timers**: Named countdown timers (*"Set a pasta timer for 8 minutes"*, *"List my timers"*, *"Cancel my timer"*) with spoken completion alerts.
- **Notes & Lists**: Voice notes and named lists (*"Take a note: ..."*, *"Add milk and eggs to my shopping list"*).
- **Weather & 5-Day Forecasts**: Current conditions, tomorrow's forecast, and 5-day outlook via Open-Meteo (no API key required) with conversational city memory.
- **News Briefings**: Public RSS headlines by category (`general`, `world`, `technology`, `business`, `science`, `health`, `sports`) or custom topic search.
- **Math, Conversions & Knowledge**: Safe AST calculator, unit/temperature/currency conversions, Wikipedia summaries, and optional LLM fallback (`GEMINI_API_KEY`, `OPENAI_API_KEY`, or local Ollama).
- **Windows Desktop & System Controls**: Open allowlisted apps, search Google/YouTube, control media/volume keys, and report CPU, memory, and battery status.
- **Compound Commands & Follow-Up Window**: Chain commands (*"Check the weather in Tokyo and set a 5 minute timer"*) and speak follow-ups within the active conversation window without repeating the wake word.
- **Companion Web Dashboard**: Built-in web UI (`--mode web` or `--web`) at `http://127.0.0.1:8765` showing live status, conversation log, timers, reminders, notes, and lists.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

## Usage

### Hands-free Voice Mode (default)
```powershell
.\.venv\Scripts\python.exe main.py
```

### Companion Web Dashboard
```powershell
.\.venv\Scripts\python.exe main.py --mode web
# Or run voice mode + web dashboard together:
.\.venv\Scripts\python.exe main.py --web
```

### Offline Whisper STT & Neural Edge-TTS
```powershell
.\.venv\Scripts\python.exe main.py --stt-backend whisper --tts-backend edge
```

### Hybrid / Text / Single Command
```powershell
.\.venv\Scripts\python.exe main.py --mode hybrid
.\.venv\Scripts\python.exe main.py --mode text
.\.venv\Scripts\python.exe main.py --once "What's the weather in Tokyo tomorrow?"
```

### Persist Preferences
```powershell
.\.venv\Scripts\python.exe main.py --city "London" --unit celsius --save-config
```

## Running Tests
```powershell
.\.venv\Scripts\pytest.exe -v
```
