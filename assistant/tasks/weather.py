"""Weather lookup and multi-day forecast service powered by Open-Meteo (no API key required)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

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
class ForecastDay:
    """Single day's weather forecast."""

    date_str: str
    condition: str
    high: float
    low: float
    precipitation_probability: int | None = None

    def day_label(self) -> str:
        try:
            d = date.fromisoformat(self.date_str)
            return d.strftime("%A")
        except ValueError:
            return self.date_str


@dataclass
class WeatherReport:
    """Structured weather snapshot and forecast for a location."""

    location: str
    temperature: float
    apparent_temperature: float
    humidity: int
    wind_speed: float
    condition: str
    high: float | None = None
    low: float | None = None
    unit: str = "celsius"
    forecast: list[ForecastDay] = field(default_factory=list)
    days_ahead: int = 0
    include_forecast: bool = False

    @property
    def unit_label(self) -> str:
        return "degrees Fahrenheit" if self.unit == "fahrenheit" else "degrees Celsius"

    def to_speech(self) -> str:
        """Format the weather report or multi-day forecast as natural spoken text."""
        if self.days_ahead > 0 and self.days_ahead < len(self.forecast):
            day = self.forecast[self.days_ahead]
            label = "Tomorrow" if self.days_ahead == 1 else f"On {day.day_label()}"
            rain_note = (
                f" There is a {day.precipitation_probability} percent chance of precipitation."
                if day.precipitation_probability is not None
                else ""
            )
            return (
                f"{label} in {self.location}, expect {day.condition} "
                f"with a high of {round(day.high)} and a low of {round(day.low)} "
                f"{self.unit_label}.{rain_note}"
            )

        if self.include_forecast and self.forecast:
            lines = [f"Here is the forecast for {self.location} in {self.unit_label}."]
            for idx, day in enumerate(self.forecast[:5]):
                label = "Today" if idx == 0 else ("Tomorrow" if idx == 1 else day.day_label())
                rain_note = (
                    f", {day.precipitation_probability} percent chance of rain"
                    if day.precipitation_probability is not None
                    else ""
                )
                lines.append(
                    f"{label}: {day.condition}, high {round(day.high)}, low {round(day.low)}{rain_note}."
                )
            return " ".join(lines)

        parts = [
            f"In {self.location}, it is currently {round(self.temperature)} {self.unit_label} "
            f"with {self.condition}.",
            f"It feels like {round(self.apparent_temperature)} {self.unit_label}, "
            f"humidity is {self.humidity} percent, and wind speed is {round(self.wind_speed)} kilometers per hour.",
        ]
        if self.high is not None and self.low is not None:
            parts.append(
                f"Today's high is {round(self.high)} and the low is {round(self.low)} degrees."
            )
        return " ".join(parts)


class WeatherService:
    """Fetches current weather and 5-day forecasts from Open-Meteo."""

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

    def get_weather(
        self,
        city: str | None = None,
        days_ahead: int = 0,
        include_forecast: bool = False,
    ) -> WeatherReport:
        """Retrieve current weather and up to 5-day daily forecast for a city."""
        target_city = (city or self.default_city or "").strip()
        if not target_city:
            target_city = self._detect_city_from_ip() or "New York"

        location_name, lat, lon = self._geocode(target_city)

        forecast_days = 5 if (include_forecast or days_ahead > 0) else 1
        params = {
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "temperature_unit": self.unit,
            "wind_speed_unit": "kmh",
            "timezone": "auto",
            "forecast_days": forecast_days,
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
        dates = daily.get("time") or []
        codes = daily.get("weather_code") or []
        highs = daily.get("temperature_2m_max") or []
        lows = daily.get("temperature_2m_min") or []
        precip = daily.get("precipitation_probability_max") or []

        forecast_list: list[ForecastDay] = []
        for idx in range(min(len(highs), len(lows))):
            d_code = int(codes[idx]) if idx < len(codes) else code
            d_precip = int(precip[idx]) if idx < len(precip) and precip[idx] is not None else None
            d_date = str(dates[idx]) if idx < len(dates) else f"Day {idx + 1}"
            forecast_list.append(
                ForecastDay(
                    date_str=d_date,
                    condition=_WMO_WEATHER_CODES.get(d_code, "changing conditions"),
                    high=float(highs[idx]),
                    low=float(lows[idx]),
                    precipitation_probability=d_precip,
                )
            )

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
            forecast=forecast_list,
            days_ahead=days_ahead,
            include_forecast=include_forecast,
        )
