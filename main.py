"""CLI entrypoint for the Voice-Activated Personal Assistant."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from assistant.config import AssistantConfig
from assistant.core import PersonalAssistant
from assistant.speech import Listener, Speaker


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Voice-Activated Personal Assistant (Reminders, Weather, News)"
    )
    parser.add_argument(
        "--mode",
        choices=("voice", "text", "hybrid"),
        default="voice",
        help="Interaction mode: hands-free voice, text-only input, or hybrid (default: voice).",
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
        default="celsius",
        help="Temperature unit for weather reports (default: celsius).",
    )
    parser.add_argument(
        "--news-category",
        default="general",
        help="Default news category (general, world, technology, business, science, health, sports).",
    )
    parser.add_argument(
        "--news-count",
        type=int,
        default=3,
        help="Default number of news headlines to read (default: 3).",
    )
    parser.add_argument(
        "--reminders-file",
        type=Path,
        default=Path("data/reminders.json"),
        help="Path to persistent reminders JSON file.",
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
        default=180,
        help="TTS speech rate in words per minute (default: 180).",
    )
    parser.add_argument(
        "--no-tts",
        action="store_true",
        help="Disable spoken TTS output and print responses only.",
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

    config = AssistantConfig(
        default_city=args.city,
        temperature_unit=args.unit,
        news_default_category=args.news_category,
        news_headline_count=args.news_count,
        reminders_file=args.reminders_file,
        mic_device_index=args.mic_index,
        tts_voice_index=args.voice_index,
        tts_rate=args.voice_rate,
        tts_enabled=not args.no_tts,
        require_wake_word=not args.no_wake_word,
    )
    if args.wake_word:
        ww = args.wake_word.strip().lower()
        config.assistant_name = args.wake_word.strip().title()
        config.wake_words = (f"hey {ww}", f"ok {ww}", f"okay {ww}", ww)

    assistant = PersonalAssistant(config=config)

    if args.once:
        try:
            assistant.handle_command(args.once, speak=True)
        finally:
            assistant.shutdown()
        return 0

    if args.mode == "text":
        assistant.run_text_loop()
    elif args.mode == "hybrid":
        assistant.run_hybrid_loop()
    else:
        assistant.run_voice_loop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
