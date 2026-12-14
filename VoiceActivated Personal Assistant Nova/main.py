"""CLI entrypoint for the Voice-Activated Personal Assistant."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from assistant.config import AssistantConfig
from assistant.core import PersonalAssistant
from assistant.speech import Listener, Speaker
from assistant.web import WebDashboardServer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Voice-Activated Personal Assistant (Reminders, Timers, Notes, Weather, News, System & LLM)"
    )
    parser.add_argument(
        "--mode",
        choices=("voice", "text", "hybrid", "web"),
        default="voice",
        help="Interaction mode: hands-free voice, text, hybrid, or web dashboard (default: voice).",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Also launch the companion web dashboard in the background.",
    )
    parser.add_argument(
        "--web-port",
        type=int,
        default=None,
        help="Port for the companion web dashboard (default: 8765).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("data/config.json"),
        help="Path to persistent JSON configuration file.",
    )
    parser.add_argument(
        "--save-config",
        action="store_true",
        help="Save CLI settings to the config file for future runs.",
    )
    parser.add_argument(
        "--wake-word",
        default=None,
        help="Custom wake word (default: 'nova').",
    )
    parser.add_argument(
        "--no-wake-word",
        action="store_true",
        help="Process all spoken phrases directly without requiring a wake word.",
    )
    parser.add_argument(
        "--city",
        default=None,
        help="Default city for weather lookups (auto-detected if omitted).",
    )
    parser.add_argument(
        "--unit",
        choices=("celsius", "fahrenheit"),
        default=None,
        help="Temperature unit for weather reports.",
    )
    parser.add_argument(
        "--stt-backend",
        choices=("google", "whisper", "auto"),
        default=None,
        help="Speech recognition backend: google, offline whisper, or auto fallback.",
    )
    parser.add_argument(
        "--whisper-model",
        default=None,
        help="Whisper model size when using --stt-backend whisper/auto (default: base.en).",
    )
    parser.add_argument(
        "--tts-backend",
        choices=("pyttsx3", "edge"),
        default=None,
        help="Text-to-speech backend: offline pyttsx3 or neural edge-tts.",
    )
    parser.add_argument(
        "--llm-provider",
        choices=("auto", "gemini", "openai", "ollama", "none"),
        default=None,
        help="Optional LLM fallback provider for open-ended questions.",
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="Optional model override for the LLM provider.",
    )
    parser.add_argument(
        "--mic-index",
        type=int,
        default=None,
        help="Audio input device index (see --list-mics).",
    )
    parser.add_argument(
        "--voice-index",
        type=int,
        default=None,
        help="TTS voice index (see --list-voices).",
    )
    parser.add_argument(
        "--voice-rate",
        type=int,
        default=None,
        help="TTS speech rate in words per minute (default: 180).",
    )
    parser.add_argument(
        "--no-tts",
        action="store_true",
        help="Disable spoken TTS output and print responses only.",
    )
    parser.add_argument(
        "--no-chimes",
        action="store_true",
        help="Disable wake/alert audio chimes.",
    )
    parser.add_argument(
        "--once",
        default=None,
        help="Execute a single command and exit.",
    )
    parser.add_argument(
        "--list-mics",
        action="store_true",
        help="List available microphone devices and exit.",
    )
    parser.add_argument(
        "--list-voices",
        action="store_true",
        help="List available TTS voices and exit.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.list_mics:
        mics = Listener.list_microphones()
        if not mics:
            print("No audio input devices found.")
        else:
            print("Available microphone devices:")
            for idx, name in mics:
                print(f"  [{idx}] {name}")
        return 0

    if args.list_voices:
        voices = Speaker.list_voices()
        if not voices:
            print("No TTS voices found.")
        else:
            print("Available TTS voices:")
            for idx, name in voices:
                print(f"  [{idx}] {name}")
        return 0

    config = AssistantConfig.load(args.config)
    if args.city is not None:
        config.default_city = args.city
    if args.unit is not None:
        config.temperature_unit = args.unit
    if args.stt_backend is not None:
        config.stt_backend = args.stt_backend
    if args.whisper_model is not None:
        config.whisper_model = args.whisper_model
    if args.tts_backend is not None:
        config.tts_backend = args.tts_backend
    if args.llm_provider is not None:
        config.llm_provider = args.llm_provider
    if args.llm_model is not None:
        config.llm_model = args.llm_model
    if args.mic_index is not None:
        config.mic_device_index = args.mic_index
    if args.voice_index is not None:
        config.tts_voice_index = args.voice_index
    if args.voice_rate is not None:
        config.tts_rate = args.voice_rate
    if args.web_port is not None:
        config.web_port = args.web_port
    if args.no_tts:
        config.tts_enabled = False
    if args.no_chimes:
        config.chimes_enabled = False
    if args.no_wake_word:
        config.require_wake_word = False
    if args.wake_word:
        ww = args.wake_word.strip().lower()
        config.assistant_name = args.wake_word.strip().title()
        config.wake_words = (f"hey {ww}", f"ok {ww}", f"okay {ww}", ww)

    if args.save_config:
        saved_path = config.save()
        print(f"Saved configuration to {saved_path}")

    assistant = PersonalAssistant(config=config)
    dashboard: WebDashboardServer | None = None

    if args.once:
        try:
            assistant.handle_command(args.once, speak=True)
        finally:
            assistant.shutdown()
        return 0

    if args.mode == "web":
        assistant.start_background_services()
        dashboard = WebDashboardServer(assistant, host=config.web_host, port=config.web_port)
        print(f"Companion dashboard running at http://{config.web_host}:{config.web_port}")
        print("Press Ctrl+C to stop.")
        try:
            dashboard.start(background=False)
        except KeyboardInterrupt:
            pass
        finally:
            dashboard.stop()
            assistant.shutdown()
        return 0

    if args.web:
        dashboard = WebDashboardServer(assistant, host=config.web_host, port=config.web_port)
        url = dashboard.start(background=True)
        print(f"Companion dashboard available at {url}")

    try:
        if args.mode == "text":
            assistant.run_text_loop()
        elif args.mode == "hybrid":
            assistant.run_hybrid_loop()
        else:
            assistant.run_voice_loop()
    finally:
        if dashboard is not None:
            dashboard.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
