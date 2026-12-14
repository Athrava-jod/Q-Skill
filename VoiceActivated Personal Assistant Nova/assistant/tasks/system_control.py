"""Safe Windows desktop control, media keys, web search, and system telemetry."""

from __future__ import annotations

import ctypes
import subprocess
import sys
import webbrowser
from urllib.parse import quote_plus

import psutil


class SystemControlError(RuntimeError):
    """Raised when a desktop or system action cannot be executed."""


_WIN_APP_COMMANDS: dict[str, list[str]] = {
    "notepad": ["notepad.exe"],
    "calculator": ["calc.exe"],
    "calc": ["calc.exe"],
    "paint": ["mspaint.exe"],
    "cmd": ["cmd.exe"],
    "command prompt": ["cmd.exe"],
    "terminal": ["wt.exe"],
    "powershell": ["powershell.exe"],
    "explorer": ["explorer.exe"],
    "file explorer": ["explorer.exe"],
    "task manager": ["taskmgr.exe"],
    "settings": ["cmd.exe", "/c", "start", "ms-settings:"],
    "vs code": ["code"],
    "vscode": ["code"],
}

_WIN_VK_CODES: dict[str, int] = {
    "mute": 0xAD,
    "unmute": 0xAD,
    "volume_down": 0xAE,
    "volume_up": 0xAF,
    "next": 0xB0,
    "previous": 0xB1,
    "stop": 0xB2,
    "play_pause": 0xB3,
}


class SystemControl:
    """Executes allowlisted desktop launches, web searches, media keys, and system checks."""

    def open_app(self, app_name: str) -> str:
        key = app_name.strip().lower()
        if key in {"browser", "chrome", "edge", "web browser"}:
            webbrowser.open("https://www.google.com")
            return f"Opening your web browser."

        cmd = _WIN_APP_COMMANDS.get(key)
        if cmd is None:
            raise SystemControlError(
                f"I don't have '{app_name}' in my allowed apps list."
            )

        try:
            subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            raise SystemControlError(f"Could not launch {app_name}: {exc}") from exc
        return f"Opening {app_name}."

    def web_search(self, query: str, engine: str = "google") -> str:
        clean = query.strip()
        if not clean:
            raise SystemControlError("Please tell me what you want to search for.")

        if engine.lower() == "youtube":
            url = f"https://www.youtube.com/results?search_query={quote_plus(clean)}"
            label = "YouTube"
        else:
            url = f"https://www.google.com/search?q={quote_plus(clean)}"
            label = "Google"

        webbrowser.open(url)
        return f"Searching {label} for {clean}."

    def media_control(self, action: str) -> str:
        key = action.strip().lower()
        vk = _WIN_VK_CODES.get(key)
        if vk is None:
            raise SystemControlError(f"Unsupported media action '{action}'.")

        if sys.platform != "win32":
            raise SystemControlError("Media key simulation is only supported on Windows.")

        user32 = ctypes.windll.user32
        repeats = 3 if key in {"volume_up", "volume_down"} else 1
        for _ in range(repeats):
            user32.keybd_event(vk, 0, 0, 0)
            user32.keybd_event(vk, 0, 2, 0)  # KEYEVENTF_KEYUP

        labels = {
            "mute": "Toggled audio mute.",
            "unmute": "Toggled audio mute.",
            "volume_up": "Turned the volume up.",
            "volume_down": "Turned the volume down.",
            "play_pause": "Toggled media play/pause.",
            "next": "Skipped to the next track.",
            "previous": "Went back to the previous track.",
            "stop": "Stopped media playback.",
        }
        return labels.get(key, "Done.")

    def get_system_status(self) -> str:
        cpu = psutil.cpu_percent(interval=0.1)
        mem = psutil.virtual_memory()
        parts = [
            f"CPU usage is {round(cpu)} percent.",
            f"Memory usage is {round(mem.percent)} percent.",
        ]
        battery = psutil.sensors_battery()
        if battery is not None:
            plug_state = "plugged in" if battery.power_plugged else "on battery"
            parts.append(
                f"Battery is at {round(battery.percent)} percent and {plug_state}."
            )
        return " ".join(parts)
