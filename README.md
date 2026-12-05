# Voice-Activated Personal Assistant (Nova)

An interactive, voice-activated Python personal assistant that integrates speech recognition (`SpeechRecognition` + `sounddevice`) and offline text-to-speech (`pyttsx3`) to handle everyday tasks:

- **Reminders**: Natural-language scheduling (e.g., *"Remind me to call mom in 15 minutes"*, *"Set a reminder for tomorrow at 9 AM to submit the report"*), JSON persistence, listing, cancellation, and a background scheduler that speaks due reminders aloud.
- **Weather**: Current conditions, feels-like temperature, humidity, wind speed, and daily high/low via [Open-Meteo](https://open-meteo.com/) (no API key required).
- **News**: Spoken headline briefings by category (`general`, `world`, `technology`, `business`, `science`, `health`, `sports`) or custom topic search via public RSS feeds.
- **Time, Date, & Interactive Modes**: Hands-free wake-word voice loop, direct voice mode, hybrid (type or press Enter to speak), text-only mode, and single-command execution.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

## Usage

### Hands-free Voice Mode (default)
Say **"Hey Nova"** (or **"Nova"**) followed by your request:
```powershell
.\.venv\Scripts\python.exe main.py
```

### Direct Voice Mode (no wake word required)
```powershell
.\.venv\Scripts\python.exe main.py --no-wake-word
```

### Hybrid Mode (type a command or press Enter to speak)
```powershell
.\.venv\Scripts\python.exe main.py --mode hybrid
```

### Text Mode (with spoken TTS responses)
```powershell
.\.venv\Scripts\python.exe main.py --mode text
```

### Single Command
```powershell
.\.venv\Scripts\python.exe main.py --once "What's the weather in Tokyo?"
```

### Inspect Audio Devices & Voices
```powershell
.\.venv\Scripts\python.exe main.py --list-mics
.\.venv\Scripts\python.exe main.py --list-voices
```

## Example Commands
- *"Hey Nova, remind me to take a break in 20 minutes"*
- *"Hey Nova, set a reminder for tomorrow at 9 AM to call the dentist"*
- *"Hey Nova, list my reminders"*
- *"Hey Nova, cancel reminder 1"*
- *"Hey Nova, what's the weather in London?"*
- *"Hey Nova, read 5 technology news headlines"*
- *"Hey Nova, read news about artificial intelligence"*
- *"Hey Nova, what time is it?"*
- *"Hey Nova, goodbye"*

## Running Tests
```powershell
.\.venv\Scripts\pytest.exe -v
```
