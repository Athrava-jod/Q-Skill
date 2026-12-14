"""Automated tests for MoodLens factory, auth, CSRF, DB isolation, and sentiment service."""

from __future__ import annotations

from datetime import datetime, timezone
import re

import pytest
from sqlalchemy import select

from app import app as default_app
from moodlens import create_app
from moodlens.config import DEFAULT_SQLITE_URI, normalize_database_url, resolve_database_uri
from moodlens.extensions import db
from moodlens.models import SentimentRecord, User
from moodlens.services.sentiment import analyze_sentiment, classify_polarity

CSRF_INPUT_RE = re.compile(r'name="csrf_token"\s+value="([^"]+)"')


def extract_csrf_token(html_bytes: bytes) -> str:
    """Extract the hidden CSRF token value from a rendered HTML form."""
    match = CSRF_INPUT_RE.search(html_bytes.decode("utf-8"))
    assert match is not None, "Expected csrf_token hidden input in HTML response"
    return match.group(1)


def register_user(
    client,
    *,
    username: str,
    email: str,
    password: str = "secret123",
    confirm_password: str | None = None,
    follow_redirects: bool = True,
):
    """Fetch registration page CSRF token and submit registration form."""
    page = client.get("/auth/register")
    token = extract_csrf_token(page.data)
    return client.post(
        "/auth/register",
        data={
            "csrf_token": token,
            "username": username,
            "email": email,
            "password": password,
            "confirm_password": password if confirm_password is None else confirm_password,
        },
        follow_redirects=follow_redirects,
    )


def login_user_client(
    client,
    *,
    identifier: str,
    password: str = "secret123",
    next_url: str | None = None,
    follow_redirects: bool = True,
):
    """Fetch login page CSRF token and submit login credentials."""
    path = f"/auth/login?next={next_url}" if next_url else "/auth/login"
    page = client.get(path)
    token = extract_csrf_token(page.data)
    payload = {"csrf_token": token, "identifier": identifier, "password": password}
    if next_url:
        payload["next"] = next_url
    return client.post("/auth/login", data=payload, follow_redirects=follow_redirects)


def logout_user_client(client):
    """Submit a CSRF-protected logout POST request."""
    page = client.get("/")
    token = extract_csrf_token(page.data)
    return client.post("/auth/logout", data={"csrf_token": token}, follow_redirects=True)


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


def test_user_password_hashing(app):
    with app.app_context():
        user = User(username="alice", email="alice@example.com")
        user.set_password("super-secret-password")
        assert user.password_hash != "super-secret-password"
        assert user.check_password("super-secret-password") is True
        assert user.check_password("wrong-password") is False


def test_csrf_protection_enforced_on_forms(client):
    assert client.post("/", data={"text": "No CSRF token"}).status_code == 400
    assert (
        client.post(
            "/auth/register",
            data={"username": "bob", "email": "bob@example.com", "password": "secret123"},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/auth/login",
            data={"identifier": "bob", "password": "secret123"},
        ).status_code
        == 400
    )

    register_user(client, username="csrfuser", email="csrf@example.com")
    assert client.post("/auth/logout").status_code == 400
    assert client.post("/history/1/delete").status_code == 400


def test_register_login_and_logout_flow(app, client):
    # Register new user
    reg_res = register_user(client, username="alice", email="Alice@Example.com")
    assert reg_res.status_code == 200
    assert b"Welcome, alice!" in reg_res.data

    with app.app_context():
        saved_user = db.session.scalar(select(User).where(User.username == "alice"))
        assert saved_user is not None
        assert saved_user.email == "alice@example.com"
        assert saved_user.password_hash != "secret123"

    # Logout and verify protected route redirects to login
    logout_res = logout_user_client(client)
    assert logout_res.status_code == 200
    assert b"You have been signed out." in logout_res.data
    assert client.get("/history/").status_code == 302

    # Duplicate username/email rejected
    dup_res = register_user(
        client,
        username="alice",
        email="other@example.com",
        follow_redirects=False,
    )
    assert dup_res.status_code == 400
    assert b"already exists" in dup_res.data

    # Wrong password rejected
    bad_login = login_user_client(client, identifier="alice", password="wrong", follow_redirects=False)
    assert bad_login.status_code == 401
    assert b"Invalid username/email or password." in bad_login.data

    # Login by email succeeds and blocks external open redirects
    good_login = login_user_client(
        client,
        identifier="alice@example.com",
        password="secret123",
        next_url="https://evil.example/steal",
        follow_redirects=False,
    )
    assert good_login.status_code == 302
    assert good_login.headers["Location"].endswith("/history/")


def test_index_get_and_post_saves_record(app, client):
    get_res = client.get("/")
    assert get_res.status_code == 200
    assert b"Analyze text sentiment in seconds" in get_res.data
    token = extract_csrf_token(get_res.data)

    post_res = client.post(
        "/",
        data={"csrf_token": token, "text": "This product is fantastic and reliable!"},
    )
    assert post_res.status_code == 200
    assert b"Positive" in post_res.data
    assert b"Polarity" in post_res.data

    empty_res = client.post("/", data={"csrf_token": token, "text": "   "})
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
        register_user(test_client, username="alice", email="alice@example.com")

        # Empty state
        empty_res = test_client.get("/history/")
        assert empty_res.status_code == 200
        assert b"No sentiment records match your current filters." in empty_res.data

        # Seed multiple records as authenticated user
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

        delete_token = extract_csrf_token(neg_res.data)
        delete_res = test_client.post(
            f"/history/{target_id}/delete",
            data={"csrf_token": delete_token, "label": "Negative"},
            follow_redirects=True,
        )
        assert delete_res.status_code == 200
        assert b"Analysis record deleted." in delete_res.data
        assert b"Terrible traffic delay today" not in delete_res.data

        # Deleting a non-existent ID returns 404
        missing_delete = test_client.post(
            f"/history/{target_id}/delete",
            data={"csrf_token": delete_token},
        )
        assert missing_delete.status_code == 404


def test_user_cannot_view_or_delete_another_users_records(app):
    alice_client = app.test_client()
    bob_client = app.test_client()
    anon_client = app.test_client()

    # Unauthenticated history access redirects to login
    assert anon_client.get("/history/").status_code == 302
    assert anon_client.post("/api/analyze", json={"text": "Anonymous public note"}).status_code == 200

    # Alice registers and analyzes a private note
    register_user(alice_client, username="alice", email="alice@example.com")
    alice_home = alice_client.get("/")
    alice_csrf = extract_csrf_token(alice_home.data)
    alice_client.post(
        "/",
        data={"csrf_token": alice_csrf, "text": "Alice private joyful reflection"},
    )

    # Bob registers and analyzes his own note
    register_user(bob_client, username="bob", email="bob@example.com")
    bob_home = bob_client.get("/")
    bob_csrf = extract_csrf_token(bob_home.data)
    bob_client.post(
        "/",
        data={"csrf_token": bob_csrf, "text": "Bob private rough morning"},
    )

    # Alice sees only Alice's record
    alice_history = alice_client.get("/history/")
    assert alice_history.status_code == 200
    assert b"Alice private joyful reflection" in alice_history.data
    assert b"Bob private rough morning" not in alice_history.data
    assert b"Anonymous public note" not in alice_history.data

    # Bob sees only Bob's record
    bob_history = bob_client.get("/history/")
    assert bob_history.status_code == 200
    assert b"Bob private rough morning" in bob_history.data
    assert b"Alice private joyful reflection" not in bob_history.data
    assert b"Anonymous public note" not in bob_history.data

    with app.app_context():
        alice_record = db.session.scalar(
            select(SentimentRecord).where(SentimentRecord.text == "Alice private joyful reflection")
        )
        assert alice_record is not None
        alice_record_id = alice_record.id

    # Bob cannot delete Alice's record even with a valid CSRF token
    bob_delete_token = extract_csrf_token(bob_history.data)
    forbidden_delete = bob_client.post(
        f"/history/{alice_record_id}/delete",
        data={"csrf_token": bob_delete_token},
    )
    assert forbidden_delete.status_code == 404

    # Verify Alice's record is still intact in the DB
    with app.app_context():
        still_exists = db.session.get(SentimentRecord, alice_record_id)
        assert still_exists is not None
        assert still_exists.text == "Alice private joyful reflection"


def test_dashboard_requires_login_and_handles_empty_state(app):
    anon_client = app.test_client()
    assert anon_client.get("/dashboard/").status_code == 302
    assert anon_client.get("/dashboard/api/metrics").status_code == 302

    # Anonymous record should never leak into a user's dashboard
    anon_client.post("/api/analyze", json={"text": "Anonymous public message"})

    alice_client = app.test_client()
    register_user(alice_client, username="alice", email="alice@example.com")

    empty_page = alice_client.get("/dashboard/")
    assert empty_page.status_code == 200
    assert b"No analyses yet" in empty_page.data
    assert b"sentiment-counts-chart" not in empty_page.data

    empty_metrics = alice_client.get("/dashboard/api/metrics")
    assert empty_metrics.status_code == 200
    assert empty_metrics.get_json() == {
        "total_analyses": 0,
        "counts": {"Positive": 0, "Neutral": 0, "Negative": 0},
        "avg_polarity": 0.0,
        "avg_subjectivity": 0.0,
        "trend": {"labels": [], "values": [], "volumes": []},
    }


def test_dashboard_metrics_chart_data_and_user_isolation(app):
    alice_client = app.test_client()
    bob_client = app.test_client()

    register_user(alice_client, username="alice", email="alice@example.com")
    alice_client.post("/api/analyze", json={"text": "I love sunny coffee mornings"})
    alice_client.post("/api/analyze", json={"text": "Terrible traffic delay today"})
    alice_client.post("/api/analyze", json={"text": "The train arrived at noon"})

    # Bob's records must not appear in Alice's dashboard
    register_user(bob_client, username="bob", email="bob@example.com")
    bob_client.post("/api/analyze", json={"text": "Bob hates terrible delays"})
    bob_client.post("/api/analyze", json={"text": "Bob loves everything"})

    # Adjust one of Alice's records to an earlier day to verify trend grouping
    day_one = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    day_two = datetime(2026, 12, 12, 15, 30, tzinfo=timezone.utc)
    with app.app_context():
        alice = db.session.scalar(select(User).where(User.username == "alice"))
        alice_records = db.session.scalars(
            select(SentimentRecord)
            .where(SentimentRecord.user_id == alice.id)
            .order_by(SentimentRecord.id.asc())
        ).all()
        assert len(alice_records) == 3
        alice_records[0].created_at = day_one
        alice_records[1].created_at = day_two
        alice_records[2].created_at = day_two
        expected_avg_polarity = round(sum(r.polarity for r in alice_records) / 3, 4)
        expected_avg_subjectivity = round(sum(r.subjectivity for r in alice_records) / 3, 4)
        expected_day_one_pol = round(alice_records[0].polarity, 4)
        expected_day_two_pol = round((alice_records[1].polarity + alice_records[2].polarity) / 2, 4)
        db.session.commit()

    metrics_res = alice_client.get("/dashboard/api/metrics")
    assert metrics_res.status_code == 200
    payload = metrics_res.get_json()
    assert payload["total_analyses"] == 3
    assert payload["counts"] == {"Positive": 1, "Neutral": 1, "Negative": 1}
    assert payload["avg_polarity"] == expected_avg_polarity
    assert payload["avg_subjectivity"] == expected_avg_subjectivity
    assert payload["trend"] == {
        "labels": ["2026-12-10", "2026-12-12"],
        "values": [expected_day_one_pol, expected_day_two_pol],
        "volumes": [1, 2],
    }

    dash_page = alice_client.get("/dashboard/")
    assert dash_page.status_code == 200
    assert b"sentiment-counts-chart" in dash_page.data
    assert b"polarity-trend-chart" in dash_page.data
    assert b"chart.js" in dash_page.data
    assert b"dashboard.js" in dash_page.data
    assert f"{expected_avg_polarity:.4f}".encode("utf-8") in dash_page.data
    assert f"{expected_avg_subjectivity:.4f}".encode("utf-8") in dash_page.data


@pytest.mark.parametrize(
    ("route", "expected_heading"),
    [
        ("/auth/login", b"Sign In"),
        ("/auth/register", b"Create Account"),
        ("/upload/", b"Batch CSV Upload"),
    ],
)
def test_blueprint_routes_render(client, route, expected_heading):
    res = client.get(route)
    assert res.status_code == 200
    assert expected_heading in res.data
