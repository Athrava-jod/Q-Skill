"""Unit tests for WeatherService and NewsService with mocked HTTP responses."""

from unittest.mock import MagicMock

import pytest
import requests

from assistant.tasks.news import NewsError, NewsService
from assistant.tasks.weather import WeatherError, WeatherService


def _mock_response(json_data=None, content: bytes = b"", status_code: int = 200):
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.content = content
    resp.json.return_value = json_data
    resp.raise_for_status.return_value = None
    return resp


def test_weather_service_success():
    session = MagicMock(spec=requests.Session)
    geo_resp = _mock_response(
        {
            "results": [
                {
                    "name": "Tokyo",
                    "admin1": "Tokyo",
                    "country": "Japan",
                    "latitude": 35.6895,
                    "longitude": 139.6917,
                }
            ]
        }
    )
    forecast_resp = _mock_response(
        {
            "current": {
                "temperature_2m": 18.4,
                "apparent_temperature": 17.2,
                "relative_humidity_2m": 55,
                "weather_code": 2,
                "wind_speed_10m": 12.6,
            },
            "daily": {
                "temperature_2m_max": [21.1],
                "temperature_2m_min": [11.8],
            },
        }
    )
    session.get.side_effect = [geo_resp, forecast_resp]

    service = WeatherService(session=session)
    report = service.get_weather("Tokyo")

    assert report.location == "Tokyo, Japan"
    assert report.condition == "partly cloudy"
    speech = report.to_speech()
    assert "Tokyo, Japan" in speech
    assert "18 degrees Celsius" in speech
    assert "partly cloudy" in speech


def test_weather_service_city_not_found():
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_response({"results": []})
    service = WeatherService(session=session)

    with pytest.raises(WeatherError, match="couldn't find"):
        service.get_weather("Atlantis")


def test_news_service_parses_and_cleans_rss():
    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>BBC News - Technology</title>
        <item>
          <title>New AI Breakthrough Announced</title>
          <description>&lt;p&gt;Researchers unveiled a &lt;b&gt;fast&lt;/b&gt; model.&lt;/p&gt;</description>
          <link>https://example.com/1</link>
        </item>
        <item>
          <title>Quantum Chip Milestone</title>
          <description>Quantum Chip Milestone - Example Source</description>
          <link>https://example.com/2</link>
        </item>
      </channel>
    </rss>"""

    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_response(content=rss_xml)

    service = NewsService(session=session)
    label, articles = service.get_headlines(category="technology", limit=2)

    assert label == "technology news"
    assert len(articles) == 2
    assert articles[0].title == "New AI Breakthrough Announced"
    assert articles[0].summary == "Researchers unveiled a fast model."
    # Duplicate short title+source summary should be suppressed
    assert articles[1].summary == ""

    briefing = service.format_briefing(label, articles)
    assert "Headline 1: New AI Breakthrough Announced." in briefing
    assert "<p>" not in briefing


def test_news_service_empty_feed_raises():
    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel><title>Empty</title></channel></rss>"""
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_response(content=rss_xml)

    service = NewsService(session=session)
    with pytest.raises(NewsError, match="No articles"):
        service.get_headlines(topic="obscuretopic")
