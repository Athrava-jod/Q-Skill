"""Speech recognition (Google + offline Whisper), neural/offline TTS, and audio chimes."""

from __future__ import annotations

import asyncio
import io
import logging
import queue
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pyttsx3
import sounddevice as sd
import speech_recognition as sr

logger = logging.getLogger(__name__)


class SpeechError(RuntimeError):
    """Raised when speech capture, recognition, or synthesis fails."""


def play_chime(kind: str = "wake", enabled: bool = True) -> None:
    """Play a subtle non-blocking sine-wave earcon chime via sounddevice."""
    if not enabled:
        return
    tones = {
        "wake": [(587.33, 0.08), (880.0, 0.11)],
        "ready": [(659.25, 0.08)],
        "done": [(783.99, 0.07), (523.25, 0.09)],
        "alert": [(880.0, 0.10), (1046.5, 0.12), (880.0, 0.10)],
    }
    seq = tones.get(kind, tones["wake"])
    sample_rate = 22050
    chunks: list[np.ndarray] = []
    for freq, dur in seq:
        t = np.linspace(0.0, dur, int(sample_rate * dur), endpoint=False, dtype=np.float32)
        fade = max(1, int(sample_rate * 0.015))
        env = np.ones_like(t)
        env[:fade] = np.linspace(0.0, 1.0, fade)
        env[-fade:] = np.linspace(1.0, 0.0, fade)
        chunks.append(0.18 * np.sin(2.0 * np.pi * freq * t) * env)
    wave_data = np.concatenate(chunks)
    try:
        sd.play(wave_data, samplerate=sample_rate, blocking=False)
    except Exception as exc:
        logger.debug("Skipping audio chime (%s): %s", kind, exc)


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
    """Thread-safe, interruptible TTS engine supporting pyttsx3 and Edge neural voices."""

    def __init__(
        self,
        enabled: bool = True,
        backend: str = "pyttsx3",
        rate: int = 180,
        volume: float = 1.0,
        voice_index: int | None = None,
        edge_voice: str = "en-US-AriaNeural",
        output_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.enabled = enabled
        self.backend = backend.lower() if backend.lower() in {"pyttsx3", "edge"} else "pyttsx3"
        self.rate = rate
        self.volume = volume
        self.voice_index = voice_index
        self.edge_voice = edge_voice
        self.output_fn = output_fn or (lambda msg: print(f"Assistant: {msg}"))

        self._queue: queue.Queue[_SpeechJob | None] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._started = False
        self._start_lock = threading.Lock()
        self._speaking = False
        self._interrupt_event = threading.Event()
        self._engine: pyttsx3.Engine | None = None

    @property
    def is_speaking(self) -> bool:
        return self._speaking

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

    def _init_pyttsx3(self) -> pyttsx3.Engine | None:
        try:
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
            logger.warning("pyttsx3 initialization failed (%s); falling back to text.", exc)
            return None

    def _speak_edge(self, text: str) -> bool:
        """Synthesize neural TTS via edge-tts and play via sounddevice."""
        try:
            import av
            import edge_tts

            async def _fetch_mp3() -> bytes:
                communicate = edge_tts.Communicate(text, self.edge_voice)
                buf = bytearray()
                async for chunk in communicate.stream():
                    if self._interrupt_event.is_set():
                        break
                    if chunk["type"] == "audio":
                        buf.extend(chunk["data"])
                return bytes(buf)

            mp3_bytes = asyncio.run(_fetch_mp3())
            if not mp3_bytes or self._interrupt_event.is_set():
                return True

            container = av.open(io.BytesIO(mp3_bytes), format="mp3")
            frames: list[np.ndarray] = []
            sample_rate = 24000
            for frame in container.decode(audio=0):
                sample_rate = frame.sample_rate
                arr = frame.to_ndarray()
                # Ensure (samples, channels) float32
                if arr.ndim == 2:
                    arr = arr.T
                if arr.dtype != np.float32:
                    arr = arr.astype(np.float32) / max(1.0, float(np.iinfo(arr.dtype).max))
                frames.append(arr)
            if not frames:
                return False

            pcm = np.concatenate(frames, axis=0) * max(0.0, min(1.0, self.volume))
            sd.play(pcm, samplerate=sample_rate, blocking=False)
            while sd.get_stream().active:
                if self._interrupt_event.wait(0.05):
                    sd.stop()
                    break
            return True
        except Exception as exc:
            logger.debug("Edge TTS failed (%s); falling back to pyttsx3.", exc)
            return False

    def _run_worker(self) -> None:
        self._engine = self._init_pyttsx3()
        try:
            while True:
                job = self._queue.get()
                if job is None:
                    self._queue.task_done()
                    break
                try:
                    if not job.text.strip() or self._interrupt_event.is_set():
                        continue
                    self._speaking = True
                    spoke = False
                    if self.backend == "edge":
                        spoke = self._speak_edge(job.text)
                    if not spoke and self._engine is not None and not self._interrupt_event.is_set():
                        self._engine.say(job.text)
                        self._engine.runAndWait()
                except Exception as exc:
                    logger.warning("TTS playback error: %s", exc)
                finally:
                    self._speaking = False
                    if job.done_event is not None:
                        job.done_event.set()
                    self._queue.task_done()
        finally:
            if self._engine is not None:
                try:
                    self._engine.stop()
                except Exception:
                    pass
                self._engine = None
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

        self._interrupt_event.clear()
        self._ensure_worker()
        done_event = threading.Event() if block else None
        self._queue.put(_SpeechJob(text=clean_text, done_event=done_event))
        if done_event is not None:
            done_event.wait()

    def interrupt(self) -> None:
        """Stop active playback immediately and clear queued utterances."""
        self._interrupt_event.set()
        try:
            sd.stop()
        except Exception:
            pass
        if self._engine is not None:
            try:
                self._engine.stop()
            except Exception:
                pass
        while True:
            try:
                item = self._queue.get_nowait()
                if item is not None and item.done_event is not None:
                    item.done_event.set()
                self._queue.task_done()
            except queue.Empty:
                break

    def stop(self) -> None:
        """Shut down the TTS background worker cleanly."""
        if not self._started:
            return
        self.interrupt()
        self._queue.put(None)
        if self._worker is not None:
            self._worker.join(timeout=3.0)
        self._started = False

    @staticmethod
    def list_voices() -> list[tuple[int, str]]:
        """Return available pyttsx3 TTS voices as (index, name) pairs."""
        try:
            engine = pyttsx3.init()
            voices = engine.getProperty("voices") or []
            return [(idx, getattr(v, "name", str(v.id))) for idx, v in enumerate(voices)]
        except Exception as exc:
            logger.warning("Unable to enumerate TTS voices: %s", exc)
            return []


class Listener:
    """Speech recognition wrapper supporting Google Web Speech and local faster-whisper."""

    def __init__(
        self,
        device_index: int | None = None,
        language: str = "en-US",
        timeout: float = 5.0,
        phrase_time_limit: float = 8.0,
        ambient_duration: float = 0.5,
        stt_backend: str = "google",
        whisper_model: str = "base.en",
        recognizer: sr.Recognizer | None = None,
    ) -> None:
        self.device_index = device_index
        self.language = language
        self.timeout = timeout
        self.phrase_time_limit = phrase_time_limit
        self.ambient_duration = ambient_duration
        self.stt_backend = (
            stt_backend.lower()
            if stt_backend.lower() in {"google", "whisper", "auto"}
            else "google"
        )
        self.whisper_model_name = whisper_model
        self.recognizer = recognizer or sr.Recognizer()
        self.recognizer.dynamic_energy_threshold = True
        self.recognizer.pause_threshold = 0.8
        self._calibrated = False
        self._whisper_model = None
        self._whisper_lock = threading.Lock()

    def _create_mic(self) -> sr.AudioSource:
        try:
            return SoundDeviceMicrophone(device_index=self.device_index)
        except Exception:
            return sr.Microphone(device_index=self.device_index)

    def _get_whisper_model(self):
        if self._whisper_model is not None:
            return self._whisper_model
        with self._whisper_lock:
            if self._whisper_model is not None:
                return self._whisper_model
            from faster_whisper import WhisperModel

            self._whisper_model = WhisperModel(
                self.whisper_model_name,
                device="cpu",
                compute_type="int8",
            )
            return self._whisper_model

    def _recognize_whisper(self, audio: sr.AudioData) -> str | None:
        raw_pcm = audio.get_raw_data(convert_rate=16000, convert_width=2)
        samples = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size == 0:
            return None
        model = self._get_whisper_model()
        lang_code = self.language.split("-")[0] if self.language else None
        segments, _ = model.transcribe(samples, language=lang_code, beam_size=1)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return text or None

    def _recognize_google(self, audio: sr.AudioData) -> str | None:
        try:
            text = self.recognizer.recognize_google(audio, language=self.language)
            return text.strip() if text else None
        except sr.UnknownValueError:
            return None
        except sr.RequestError as exc:
            raise SpeechError(f"Speech recognition service error: {exc}") from exc

    def _recognize_audio(self, audio: sr.AudioData) -> str | None:
        if self.stt_backend == "whisper":
            try:
                return self._recognize_whisper(audio)
            except Exception as exc:
                raise SpeechError(f"Offline Whisper transcription failed: {exc}") from exc

        if self.stt_backend == "auto":
            try:
                return self._recognize_google(audio)
            except SpeechError:
                logger.info("Google STT unavailable; falling back to local Whisper.")
                try:
                    return self._recognize_whisper(audio)
                except Exception as exc:
                    raise SpeechError(f"All STT backends failed: {exc}") from exc

        return self._recognize_google(audio)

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
        """Transcribe a WAV/AIFF/FLAC audio file."""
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
    """Detect whether text contains a wake word and return (matched, remainder)."""
    normalized = text.strip()
    if not normalized:
        return False, ""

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
