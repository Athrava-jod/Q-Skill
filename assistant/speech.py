"""Speech recognition (STT) and text-to-speech (TTS) integrations."""

from __future__ import annotations

import logging
import queue
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pyttsx3
import sounddevice as sd
import speech_recognition as sr

logger = logging.getLogger(__name__)


class SpeechError(RuntimeError):
    """Raised when speech capture, recognition, or synthesis fails."""


class _SoundDeviceStream:
    """Adapter exposing a PyAudio-compatible .read(frames) method over sounddevice."""

    def __init__(self, raw_stream: sd.RawInputStream) -> None:
        self._raw_stream = raw_stream

    def read(self, frames: int, exception_on_overflow: bool = False) -> bytes:
        data, overflowed = self._raw_stream.read(frames)
        if overflowed:
            logger.debug("Microphone input buffer overflowed.")
        return bytes(data)

    def close(self) -> None:
        self._raw_stream.stop()
        self._raw_stream.close()


class SoundDeviceMicrophone(sr.AudioSource):
    """SpeechRecognition AudioSource backed by sounddevice (no PyAudio build needed)."""

    def __init__(
        self,
        device_index: int | None = None,
        sample_rate: int = 16000,
        chunk_size: int = 1024,
    ) -> None:
        self.device_index = device_index
        self.SAMPLE_RATE = sample_rate
        self.CHUNK = chunk_size
        self.SAMPLE_WIDTH = 2  # int16
        self.stream: _SoundDeviceStream | None = None
        self._raw_stream: sd.RawInputStream | None = None

    def __enter__(self) -> SoundDeviceMicrophone:
        self._raw_stream = sd.RawInputStream(
            samplerate=self.SAMPLE_RATE,
            blocksize=self.CHUNK,
            device=self.device_index,
            channels=1,
            dtype="int16",
        )
        self._raw_stream.start()
        self.stream = _SoundDeviceStream(self._raw_stream)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.stream is not None:
            try:
                self.stream.close()
            finally:
                self.stream = None
                self._raw_stream = None


@dataclass
class _SpeechJob:
    text: str
    done_event: threading.Event | None = None


class Speaker:
    """Thread-safe text-to-speech engine powered by pyttsx3."""

    def __init__(
        self,
        enabled: bool = True,
        rate: int = 180,
        volume: float = 1.0,
        voice_index: int | None = None,
        output_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.enabled = enabled
        self.rate = rate
        self.volume = volume
        self.voice_index = voice_index
        self.output_fn = output_fn or (lambda msg: print(f"Assistant: {msg}"))

        self._queue: queue.Queue[_SpeechJob | None] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._started = False
        self._start_lock = threading.Lock()

    def _ensure_worker(self) -> None:
        if not self.enabled or self._started:
            return
        with self._start_lock:
            if self._started:
                return
            self._worker = threading.Thread(
                target=self._run_worker,
                name="tts-speaker-worker",
                daemon=True,
            )
            self._worker.start()
            self._started = True

    def _init_engine(self) -> pyttsx3.Engine | None:
        try:
            # Windows SAPI5 uses COM; ensure COM is initialized on this worker thread.
            try:
                import pythoncom  # type: ignore

                pythoncom.CoInitialize()
            except Exception:
                pass

            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
            engine.setProperty("volume", max(0.0, min(1.0, self.volume)))
            if self.voice_index is not None:
                voices = engine.getProperty("voices") or []
                if 0 <= self.voice_index < len(voices):
                    engine.setProperty("voice", voices[self.voice_index].id)
            return engine
        except Exception as exc:
            logger.warning("TTS engine initialization failed (%s); falling back to text.", exc)
            return None

    def _run_worker(self) -> None:
        engine = self._init_engine()
        try:
            while True:
                job = self._queue.get()
                if job is None:
                    self._queue.task_done()
                    break
                try:
                    if engine is not None and job.text.strip():
                        engine.say(job.text)
                        engine.runAndWait()
                except Exception as exc:
                    logger.warning("TTS playback error: %s", exc)
                finally:
                    if job.done_event is not None:
                        job.done_event.set()
                    self._queue.task_done()
        finally:
            if engine is not None:
                try:
                    engine.stop()
                except Exception:
                    pass
            try:
                import pythoncom  # type: ignore

                pythoncom.CoUninitialize()
            except Exception:
                pass

    def speak(self, text: str, block: bool = True) -> None:
        """Display text and speak it aloud if TTS is enabled."""
        clean_text = text.strip()
        if not clean_text:
            return
        self.output_fn(clean_text)

        if not self.enabled:
            return

        self._ensure_worker()
        done_event = threading.Event() if block else None
        self._queue.put(_SpeechJob(text=clean_text, done_event=done_event))
        if done_event is not None:
            done_event.wait()

    def stop(self) -> None:
        """Shut down the TTS background worker cleanly."""
        if not self._started:
            return
        self._queue.put(None)
        if self._worker is not None:
            self._worker.join(timeout=3.0)
        self._started = False

    @staticmethod
    def list_voices() -> list[tuple[int, str]]:
        """Return available TTS voices as (index, name) pairs."""
        try:
            engine = pyttsx3.init()
            voices = engine.getProperty("voices") or []
            return [(idx, getattr(v, "name", str(v.id))) for idx, v in enumerate(voices)]
        except Exception as exc:
            logger.warning("Unable to enumerate TTS voices: %s", exc)
            return []


class Listener:
    """Speech recognition wrapper supporting microphone and audio-file input."""

    def __init__(
        self,
        device_index: int | None = None,
        language: str = "en-US",
        timeout: float = 5.0,
        phrase_time_limit: float = 8.0,
        ambient_duration: float = 0.5,
        recognizer: sr.Recognizer | None = None,
    ) -> None:
        self.device_index = device_index
        self.language = language
        self.timeout = timeout
        self.phrase_time_limit = phrase_time_limit
        self.ambient_duration = ambient_duration
        self.recognizer = recognizer or sr.Recognizer()
        self.recognizer.dynamic_energy_threshold = True
        self.recognizer.pause_threshold = 0.8
        self._calibrated = False

    def _create_mic(self) -> sr.AudioSource:
        try:
            return SoundDeviceMicrophone(device_index=self.device_index)
        except Exception:
            return sr.Microphone(device_index=self.device_index)

    def _recognize_audio(self, audio: sr.AudioData) -> str | None:
        try:
            text = self.recognizer.recognize_google(audio, language=self.language)
            return text.strip() if text else None
        except sr.UnknownValueError:
            return None
        except sr.RequestError as exc:
            raise SpeechError(
                f"Speech recognition service error: {exc}"
            ) from exc

    def listen_once(
        self,
        timeout: float | None = None,
        phrase_time_limit: float | None = None,
    ) -> str | None:
        """Capture a single spoken utterance from the microphone and transcribe it."""
        effective_timeout = self.timeout if timeout is None else timeout
        effective_limit = (
            self.phrase_time_limit if phrase_time_limit is None else phrase_time_limit
        )
        try:
            with self._create_mic() as source:
                if not self._calibrated and self.ambient_duration > 0:
                    self.recognizer.adjust_for_ambient_noise(
                        source, duration=self.ambient_duration
                    )
                    self._calibrated = True
                audio = self.recognizer.listen(
                    source,
                    timeout=effective_timeout,
                    phrase_time_limit=effective_limit,
                )
        except sr.WaitTimeoutError:
            return None
        except Exception as exc:
            raise SpeechError(f"Microphone capture failed: {exc}") from exc

        return self._recognize_audio(audio)

    def recognize_audio_file(self, wav_path: str | Path) -> str | None:
        """Transcribe a WAV/AIFF/FLAC audio file using SpeechRecognition."""
        path = Path(wav_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")
        with sr.AudioFile(str(path)) as source:
            audio = self.recognizer.record(source)
        return self._recognize_audio(audio)

    @staticmethod
    def list_microphones() -> list[tuple[int, str]]:
        """List available audio input devices as (index, name) pairs."""
        devices = sd.query_devices()
        return [
            (idx, dev["name"])
            for idx, dev in enumerate(devices)
            if dev.get("max_input_channels", 0) > 0
        ]


def extract_wake_command(
    text: str,
    wake_words: tuple[str, ...] | list[str],
) -> tuple[bool, str]:
    """Detect whether text contains a wake word and return (matched, remainder).

    Examples:
        "Hey Nova, what's the weather?" -> (True, "what's the weather?")
        "Nova" -> (True, "")
        "what time is it" -> (False, "")
    """
    normalized = text.strip()
    if not normalized:
        return False, ""

    # Sort longest-first so "hey nova" matches before "nova".
    sorted_words = sorted((w.strip() for w in wake_words if w.strip()), key=len, reverse=True)
    for wake in sorted_words:
        pattern = re.compile(
            rf"^(?:hi|hello)?[\s,]*{re.escape(wake)}\b[\s,:\-?!.]*(.*)$",
            re.IGNORECASE,
        )
        match = pattern.match(normalized)
        if match:
            return True, match.group(1).strip()

    return False, ""
