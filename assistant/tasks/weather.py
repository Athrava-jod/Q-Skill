"""Weather lookup service powered by Open-Meteo (no API key required)."""

from __future__ import annotations

from dataclasses import dataclass

import requests


class WeatherError(RuntimeError):
    """Raised when weather data cannot be fetched or parsed."""


_WMO_WEATHER_CODES: dict[int, str] = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    56: "light freezing drizzle",
    57: "dense freezing drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "heavy freezing rain",
    71: "slight snow",
    73: "moderate snow",
    75: "heavy snow",
    77: "snow grains",
    80: "slight rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    85: "slight snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    99: "thunderstorm with heavy hail",
}


@dataclass
class WeatherReport:
    """Structured weather snapshot for a location."""

    location: str
    temperature: float
    apparent_temperature: float
    humidity: int
    wind_speed: float
    condition: str
    high: float | None = None
    low: float | None = None
    unit: str = "celsius"

    @property
    def unit_label(self) -> str:
        return "degrees Fahrenheit" if self.unit == "fahrenheit" else "degrees Celsius"

    @property
    def short_unit(self) -> str:
        return "°F" if self.unit == "fahrenheit" else "°C"

    def to_speech(self) -> str:
        """Format the weather report as natural spoken text."""
        parts = [
            f"In {self.location}, it is currently {round(self.temperature)} {self.unit_label} "
            f"with {self.condition}.",
            f"It feels like {round(self.apparent_temperature)} {self.unit_label}, "
            f"humidity is {self.humidity} percent, and wind speed is {round(self.wind_speed)} kilometers per hour.",
        ]
        if self.high is not None and self.low is not None:
            parts.append(
                f"Today's high is {round(self.high)} and the low is {round(self.low)} {self.short_unit}."
            )
        return " ".join(parts)


class WeatherService:
    """Fetches current weather and daily highs/lows from Open-Meteo."""

    GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
    FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
    IP_GEO_URL = "https://ipwho.is/"

    def __init__(
        self,
        default_city: str | None = None,
        unit: str = "celsius",
        timeout: float = 10.0,
        session: requests.Session | None = None,
    ) -> None:
        self.default_city = default_city
        self.unit = unit.lower() if unit.lower() in {"celsius", "fahrenheit"} else "celsius"
        self.timeout = timeout
        self.session = session or requests.Session()

    def _detect_city_from_ip(self) -> str | None:
        try:
            resp = self.session.get(self.IP_GEO_URL, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            if data.get("success") and data.get("city"):
                return str(data["city"])
        except Exception:
            return None
        return None

    def _geocode(self, city: str) -> tuple[str, float, float]:
        try:
            resp = self.session.get(
                self.GEOCODE_URL,
                params={"name": city, "count": 1, "language": "en", "format": "json"},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            payload = resp.json()
        except requests.RequestException as exc:
            raise WeatherError(f"Failed to look up location '{city}': {exc}") from exc

        results = payload.get("results") or []
        if not results:
            raise WeatherError(f"I couldn't find weather coordinates for '{city}'.")

        place = results[0]
        name = place.get("name", city)
        country = place.get("country")
        admin1 = place.get("admin1")
        display_parts = [name]
        if admin1 and admin1 != name:
            display_parts.append(admin1)
        if country:
            display_parts.append(country)
        return ", ".join(display_parts), float(place["latitude"]), float(place["longitude"])

    def get_weather(self, city: str | None = None) -> WeatherReport:
        """Retrieve current weather conditions for the requested or default city."""
        target_city = (city or self.default_city or "").strip()
        if not target_city:
            target_city = self._detect_city_from_ip() or "New York"

        location_name, lat, lon = self._geocode(target_city)

        params = {
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
            "daily": "temperature_2m_max,temperature_2m_min",
            "temperature_unit": self.unit,
            "wind_speed_unit": "kmh",
            "timezone": "auto",
            "forecast_days": 1,
        }

        try:
            resp = self.session.get(self.FORECAST_URL, params=params, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            raise WeatherError(f"Failed to fetch weather forecast: {exc}") from exc

        current = data.get("current")
        if not current:
            raise WeatherError("Weather service returned an unexpected response.")

        code = int(current.get("weather_code", -1))
        condition = _WMO_WEATHER_CODES.get(code, "changing conditions")

        daily = data.get("daily") or {}
        highs = daily.get("temperature_2m_max") or []
        lows = daily.get("temperature_2m_min") or []

        return WeatherReport(
            location=location_name,
            temperature=float(current["temperature_2m"]),
            apparent_temperature=float(current["apparent_temperature"]),
            humidity=int(current["relative_humidity_2m"]),
            wind_speed=float(current["wind_speed_10m"]),
            condition=condition,
            high=float(highs[0]) if highs else None,
            low=float(lows[0]) if lows else None,
            unit=self.unit,
        )
