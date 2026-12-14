"""Automated tests for the MoodLens application factory, blueprints, and service."""

from __future__ import annotations

import pytest

from app import app as default_app
from moodlens import create_app
from moodlens.services.sentiment import analyze_sentiment, classify_polarity


@pytest.fixture()
def client():
    """Return a Flask test client configured for isolated testing."""
    app = create_app("testing")
    with app.test_client() as test_client:
        yield test_client


def test_create_app_registers_expected_blueprints():
    app = create_app("testing", {"POLARITY_THRESHOLD": 0.1})
    assert app.testing is True
    assert app.config["POLARITY_THRESHOLD"] == 0.1
    assert {"main", "auth", "history", "dashboard", "upload"}.issubset(app.blueprints.keys())
    assert default_app is not None


def test_classify_polarity_boundaries():
    assert classify_polarity(0.5) == "Positive"
    assert classify_polarity(-0.5) == "Negative"
    assert classify_polarity(0.0) == "Neutral"
    assert classify_polarity(0.05) == "Neutral"
    assert classify_polarity(-0.05) == "Neutral"


def test_analyze_sentiment_positive_negative_and_empty():
    positive = analyze_sentiment("I love this wonderful application!")
    assert positive.label == "Positive"
    assert positive.polarity > 0.05
    assert 0.0 <= positive.subjectivity <= 1.0

    negative = analyze_sentiment("This is terrible and disappointing.")
    assert negative.label == "Negative"
    assert negative.polarity < -0.05

    with pytest.raises(ValueError):
        analyze_sentiment("   ")


def test_index_get_and_post_flow(client):
    get_res = client.get("/")
    assert get_res.status_code == 200
    assert b"Analyze text sentiment in seconds" in get_res.data

    post_res = client.post("/", data={"text": "This product is fantastic and reliable!"})
    assert post_res.status_code == 200
    assert b"Positive" in post_res.data
    assert b"Polarity" in post_res.data

    empty_res = client.post("/", data={"text": "   "})
    assert empty_res.status_code == 200
    assert b"Please enter some text to analyze." in empty_res.data


def test_api_analyze_endpoint(client):
    res = client.post("/api/analyze", json={"text": "What a great and joyful day!"})
    assert res.status_code == 200
    payload = res.get_json()
    assert payload["label"] == "Positive"
    assert payload["polarity"] > 0.05
    assert "subjectivity" in payload

    bad_res = client.post("/api/analyze", json={"text": ""})
    assert bad_res.status_code == 400
    assert "error" in bad_res.get_json()

    missing_res = client.post("/api/analyze", json={})
    assert missing_res.status_code == 400


def test_health_endpoint(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.get_json() == {"status": "ok"}


@pytest.mark.parametrize(
    ("route", "expected_heading"),
    [
        ("/auth/login", b"User Login"),
        ("/auth/register", b"Create Account"),
        ("/history/", b"Analysis History"),
        ("/dashboard/", b"Sentiment Dashboard"),
        ("/upload/", b"Batch CSV Upload"),
    ],
)
def test_blueprint_routes_render(client, route, expected_heading):
    res = client.get(route)
    assert res.status_code == 200
    assert expected_heading in res.data


def test_auth_logout_redirects_home(client):
    res = client.post("/auth/logout")
    assert res.status_code == 302
    assert res.headers["Location"].endswith("/")
