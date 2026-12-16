
# MoodLens — Product Requirements Document (PRD)

## 1. Overview
**MoodLens** is a Flask + TextBlob web application for fast, transparent text sentiment analysis. It evaluates natural-language text for **polarity** (`-1.0` to `+1.0`), **subjectivity** (`0.0` to `1.0`), and overall sentiment classification (**Positive**, **Neutral**, **Negative**).

To support upcoming multi-user and batch-analytics capabilities without coupling business logic to a single monolithic script, MoodLens is structured around a Flask **Application Factory** (`create_app`) and modular **Blueprints**.

---

## 2. Architecture Summary

```text
MoodLens/
├── app.py                     # Thin WSGI/CLI entrypoint (exposes create_app() and app)
├── PRD.md                     # Product Requirements Document
├── test_app.py                # Automated test suite (pytest / unittest)
├── requirements.txt           # Pinned Python dependencies
└── moodlens/
    ├── __init__.py            # Application factory: create_app()
    ├── config.py              # Environment configs (Development, Testing, Production)
    ├── extensions.py          # Extension hooks (DB, LoginManager, etc.)
    ├── services/
    │   └── sentiment.py       # TextBlob sentiment analysis domain service
    ├── blueprints/
    │   ├── main/              # Core single-text analysis UI & JSON API (/)
    │   ├── auth/              # User authentication & session management (/auth)
    │   ├── history/           # Saved analysis history & filtering (/history)
    │   ├── dashboard/         # Aggregated sentiment analytics & charts (/dashboard)
    │   └── upload/            # Batch CSV upload & export (/upload)
    ├── templates/             # Jinja2 HTML templates (base + blueprint views)
    └── static/                # CSS and JS assets
```

---

## 3. Existing Core Capabilities (v1.0 — Implemented)

### 3.1 Single-Text Sentiment Analysis
- **Web UI (`GET /`, `POST /`)**: Users enter arbitrary text in the web form and receive:
  - Sentiment label (`Positive`, `Neutral`, or `Negative`) based on polarity thresholds (`> 0.05` Positive, `< -0.05` Negative, otherwise Neutral).
  - Polarity score (`-1.0` to `+1.0`, rounded for display).
  - Subjectivity score (`0.0` to `1.0`, objective to subjective).
- **JSON API (`POST /api/analyze`)**:
  - Request body: `{ "text": "..." }`
  - Response (`200 OK`): `{ "text": "...", "label": "...", "polarity": float, "subjectivity": float }`
  - Validation (`400 Bad Request`): Returns JSON error if `text` is missing, non-string, or blank after trimming.
- **Health Check (`GET /health`)**: Returns `{ "status": "ok" }` with `200 OK`.

---

## 4. Planned & Scaffolded Features (v2.0 Roadmap)

Each feature below is isolated into its own Flask Blueprint and shares the `moodlens/services/sentiment.py` domain service.

### 4.1 Login & User Authentication (`auth` Blueprint — `/auth`)
- **Goal**: Give users private accounts so their analyses, history, and dashboards are scoped to their workspace.
- **Routes**:
  - `GET/POST /auth/login` — Email/username + password authentication.
  - `GET/POST /auth/register` — Account creation with password hashing (e.g., Werkzeug / Argon2 / PBKDF2).
  - `POST /auth/logout` — Terminate user session.
- **Requirements**:
  - Integrate `Flask-Login` and `SQLAlchemy` via `moodlens/extensions.py`.
  - Support anonymous single-text analysis on `/` while gating persistent history, dashboards, and saved CSV jobs behind authenticated sessions.
  - CSRF protection on all state-changing forms; secure session cookies (`HttpOnly`, `SameSite=Lax`).
- **Acceptance Criteria**:
  - Unauthenticated users visiting protected routes are redirected to `/auth/login`.
  - Passwords are never stored in plaintext; invalid credentials show a generic error message.

### 4.2 Analysis History (`history` Blueprint — `/history`)
- **Goal**: Persist and browse past single-text and batch sentiment analyses.
- **Routes**:
  - `GET /history/` — Paginated table of past analyses ordered newest-first.
  - `GET /history/<int:item_id>` — Detail view of a saved analysis.
  - `POST /history/<int:item_id>/delete` — Delete a specific record owned by the user.
  - `GET /history/export` — Export filtered history as CSV or JSON.
- **Data Model (`SentimentRecord`)**:
  - `id`, `user_id` (FK), `source` (`manual` | `csv`), `batch_id` (nullable FK), `text`, `label`, `polarity`, `subjectivity`, `created_at`.
- **Requirements**:
  - Filter by sentiment label (`Positive`, `Neutral`, `Negative`), source type, date range, and keyword search.
  - Strict ownership enforcement: users can only read or delete their own records.
- **Acceptance Criteria**:
  - Every authenticated analysis on `/` or `/upload` automatically persists a `SentimentRecord`.
  - Pagination and filters preserve query parameters across pages.

### 4.3 Analytics Dashboard (`dashboard` Blueprint — `/dashboard`)
- **Goal**: Provide visual insights into sentiment trends and volume over time.
- **Routes**:
  - `GET /dashboard/` — Interactive summary dashboard.
  - `GET /dashboard/api/metrics` — JSON aggregations for frontend charts.
- **Metrics & Visualizations**:
  - **KPI Cards**: Total analyses, average polarity, average subjectivity, and Positive / Neutral / Negative percentage breakdown.
  - **Time-Series Trend**: Daily/weekly average polarity and volume chart.
  - **Distribution Histogram**: Polarity & subjectivity score distribution.
  - **Recent Activity**: Quick links to latest single analyses and CSV batches.
- **Requirements**:
  - Support date-range filtering (`7d`, `30d`, `90d`, `all`).
  - Handle empty states gracefully for new users with zero records.
- **Acceptance Criteria**:
  - KPI totals and percentages match the underlying `SentimentRecord` query for the selected period.

### 4.4 Batch CSV Upload (`upload` Blueprint — `/upload`)
- **Goal**: Allow users to analyze hundreds or thousands of rows of text from a CSV file in one step.
- **Routes**:
  - `GET /upload/` — Upload form and list of recent batch jobs.
  - `POST /upload/` — Validate CSV, detect/select text column, run sentiment analysis per row, store results, and return summary.
  - `GET /upload/<batch_id>/download` — Download enriched CSV with `sentiment_label`, `polarity`, and `subjectivity` columns appended.
- **Requirements**:
  - Validate file extension (`.csv`), MIME type, UTF-8 decoding (with fallback handling), and configurable max file size (`MAX_CONTENT_LENGTH`, e.g., 5 MB) and max row limit per synchronous request.
  - Allow user to specify the target text column name (defaulting to `text`, `comment`, `review`, or `feedback` auto-detection).
  - Skip or flag empty text rows cleanly without aborting the entire batch.
  - Reuse `analyze_sentiment()` from `moodlens/services/sentiment.py` for 100% scoring consistency with single-text analysis.
- **Acceptance Criteria**:
  - Uploading a valid CSV produces an enriched downloadable CSV preserving all original columns plus `sentiment_label`, `polarity`, and `subjectivity`.
  - Malformed CSVs, missing target columns, or oversized files return clear `400`/`413` validation feedback without crashing.

---

## 5. Non-Functional Requirements
- **Modularity**: Blueprints must remain decoupled; shared logic lives in `moodlens/services/`.
- **Configurability**: Secrets, database URIs, upload limits, and polarity thresholds are driven by `moodlens/config.py` and environment variables.
- **Testability**: `create_app("testing")` runs isolated unit and integration tests without side effects on development data.
