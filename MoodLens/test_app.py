"""Automated tests for the MoodLens application factory, blueprints, DB, and service."""

from __future__ import annotations

import pytest
from sqlalchemy import select

from app import app as default_app
from moodlens import create_app
from moodlens.config import DEFAULT_SQLITE_URI, normalize_database_url, resolve_database_uri
from moodlens.extensions import db
from moodlens.models import SentimentRecord
from moodlens.services.sentiment import analyze_sentiment, classify_polarity


@pytest.fixture()
def app():
    """Return an isolated Flask application backed by an in-memory SQLite DB."""
    flask_app = create_app("testing", {"SQLALCHEMY_DATABASE_URI": "sqlite:///:memory:"})
    yield flask_app


@pytest.fixture()
def client(app):
    """Return a Flask test client for the isolated application."""
    with app.test_client() as test_client:
        yield test_client


def test_create_app_registers_expected_blueprints(app):
    assert app.testing is True
    assert {"main", "auth", "history", "dashboard", "upload"}.issubset(app.blueprints.keys())
    assert default_app is not None


def test_database_url_configuration(monkeypatch, tmp_path):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert resolve_database_uri() == DEFAULT_SQLITE_URI

    monkeypatch.setenv("DATABASE_URL", "postgres://user:pass@localhost:5432/moodlens")
    assert resolve_database_uri() == "postgresql://user:pass@localhost:5432/moodlens"

    assert (
        normalize_database_url("postgresql://user:pass@db.internal:5432/prod")
        == "postgresql://user:pass@db.internal:5432/prod"
    )

    sqlite_file = tmp_path / "custom.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{sqlite_file.as_posix()}")
    dev_app = create_app("development")
    assert dev_app.config["SQLALCHEMY_DATABASE_URI"] == f"sqlite:///{sqlite_file.as_posix()}"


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


def test_index_get_and_post_saves_record(app, client):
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

    with app.app_context():
        records = db.session.scalars(select(SentimentRecord)).all()
        assert len(records) == 1
        assert records[0].text == "This product is fantastic and reliable!"
        assert records[0].label == "Positive"
        assert records[0].polarity > 0.05
        assert records[0].created_at is not None


def test_api_analyze_endpoint_persists_record(app, client):
    res = client.post("/api/analyze", json={"text": "What a great and joyful day!"})
    assert res.status_code == 200
    payload = res.get_json()
    assert payload["label"] == "Positive"
    assert payload["polarity"] > 0.05
    assert "subjectivity" in payload
    assert isinstance(payload["id"], int)
    assert "created_at" in payload

    bad_res = client.post("/api/analyze", json={"text": ""})
    assert bad_res.status_code == 400
    assert "error" in bad_res.get_json()

    missing_res = client.post("/api/analyze", json={})
    assert missing_res.status_code == 400

    with app.app_context():
        assert db.session.scalar(db.select(db.func.count()).select_from(SentimentRecord)) == 1


def test_health_endpoint(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.get_json() == {"status": "ok"}


def test_history_filtering_search_pagination_and_delete(tmp_path):
    db_path = tmp_path / "history_test.db"
    test_app = create_app(
        "testing",
        {
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{db_path.as_posix()}",
            "HISTORY_PER_PAGE": 2,
        },
    )

    with test_app.test_client() as test_client:
        # Empty state
        empty_res = test_client.get("/history/")
        assert empty_res.status_code == 200
        assert b"No sentiment records match your current filters." in empty_res.data

        # Seed multiple records via API
        test_client.post("/api/analyze", json={"text": "I love sunny coffee mornings"})
        test_client.post("/api/analyze", json={"text": "Terrible traffic delay today"})
        test_client.post("/api/analyze", json={"text": "The train arrived at noon"})
        test_client.post("/api/analyze", json={"text": "Awesome espresso and friendly staff"})

        # Page 1 should show newest 2 of 4
        page_1 = test_client.get("/history/")
        assert page_1.status_code == 200
        assert b"Page 1 of 2" in page_1.data
        assert b"Awesome espresso and friendly staff" in page_1.data
        assert b"The train arrived at noon" in page_1.data
        assert b"I love sunny coffee mornings" not in page_1.data

        # Page 2 should show oldest 2
        page_2 = test_client.get("/history/?page=2")
        assert page_2.status_code == 200
        assert b"Page 2 of 2" in page_2.data
        assert b"Terrible traffic delay today" in page_2.data
        assert b"I love sunny coffee mornings" in page_2.data

        # Filter by label
        neg_res = test_client.get("/history/?label=Negative")
        assert neg_res.status_code == 200
        assert b"Terrible traffic delay today" in neg_res.data
        assert b"Awesome espresso and friendly staff" not in neg_res.data

        # Search query (case-insensitive)
        search_res = test_client.get("/history/?q=ESPRESSO")
        assert search_res.status_code == 200
        assert b"Awesome espresso and friendly staff" in search_res.data
        assert b"Terrible traffic delay today" not in search_res.data

        # Delete a specific record while preserving active filters
        with test_app.app_context():
            target = db.session.scalar(
                select(SentimentRecord).where(SentimentRecord.text == "Terrible traffic delay today")
            )
            assert target is not None
            target_id = target.id

        delete_res = test_client.post(
            f"/history/{target_id}/delete",
            data={"label": "Negative"},
            follow_redirects=True,
        )
        assert delete_res.status_code == 200
        assert b"Analysis record deleted." in delete_res.data
        assert b"Terrible traffic delay today" not in delete_res.data

        # Deleting a non-existent ID returns 404
        missing_delete = test_client.post(f"/history/{target_id}/delete")
        assert missing_delete.status_code == 404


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
