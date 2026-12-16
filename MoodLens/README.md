# MoodLens

MoodLens is a **Flask + TextBlob** sentiment analysis web application built with an application factory (`create_app`), modular blueprints, SQLAlchemy persistence, Flask-Login authentication with CSRF protection, a Chart.js analytics dashboard, and formula-injection-safe batch CSV analysis.

## Features
- **Single-Text Analyzer (`/`, `/api/analyze`)**: Evaluates polarity (`-1.0` to `+1.0`), subjectivity (`0.0` to `1.0`), and sentiment label (`Positive`, `Neutral`, `Negative`).
- **Authentication (`/auth/register`, `/auth/login`, `/auth/logout`)**: Flask-Login sessions, salted Werkzeug password hashes, and Flask-WTF CSRF protection.
- **History (`/history/`)**: User-scoped paginated history with label filtering, keyword search, and record deletion.
- **Analytics Dashboard (`/dashboard/`)**: User-scoped Chart.js visualizations for sentiment counts and daily polarity trends, with empty-state handling.
- **Batch CSV Upload (`/upload/`)**: Validates `.csv` files (max 1 MB, max 500 rows, required `text` column), renders a results table and summary, and exports a CSV protected against spreadsheet formula injection.

---

## Local Setup

### 1. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
```

**Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables (Optional Locally)
Copy `.env.example` to `.env` or export environment variables in your shell:
- `FLASK_ENV=development` (default)
- `SECRET_KEY` — random secret string for Flask sessions and CSRF tokens (falls back to a dev key locally)
- `DATABASE_URL` — defaults to local SQLite (`instance/moodlens.db`) when omitted

### 3. Run the App Locally
```bash
python app.py
```
Then open `http://127.0.0.1:5000`.

### 4. Run Tests
```bash
pytest -v
```

---

## Deploying to Vercel with Hosted PostgreSQL

### 1. Provision a Hosted PostgreSQL Database
Create a PostgreSQL database on any hosted provider (such as **Neon**, **Supabase**, **Vercel Postgres**, or **Railway**) and copy its connection string, for example:
```text
postgresql://USER:PASSWORD@HOST:5432/DATABASE?sslmode=require
```
> Both `postgres://` and `postgresql://` schemes are supported; MoodLens automatically normalizes `postgres://` to `postgresql://` for SQLAlchemy.

### 2. Review Vercel Configuration Files
The repository includes the required Vercel files:
- `vercel.json` — routes all requests to `api/index.py` via `@vercel/python`
- `api/index.py` — exports the WSGI `app` instance from `app.py`
- `.vercelignore` — excludes `.venv/`, `.pytest_cache/`, local `.db` files, and `.env` from deployment bundles
- `requirements.txt` — includes `Flask`, `Flask-SQLAlchemy`, `Flask-Login`, `Flask-WTF`, `textblob`, and `psycopg2-binary`

### 3. Configure Environment Variables in Vercel
In your Vercel project (**Settings → Environment Variables**), add:
- `FLASK_ENV` = `production`
- `SECRET_KEY` = `<long-random-secret-string>` (e.g. generated with `python -c "import secrets; print(secrets.token_hex(32))"`)
- `DATABASE_URL` = `<your-postgresql-connection-string>`

### 4. Deploy
Using the Vercel CLI:
```bash
npm i -g vercel
vercel --prod
```
Or push the repository to GitHub/GitLab/Bitbucket and import it in the Vercel dashboard.

### 5. Production Notes (TextBlob & Serverless Filesystem)
- **TextBlob Sentiment**: `TextBlob(...).sentiment` uses TextBlob's bundled `PatternAnalyzer` (`en-sentiment.xml`), which runs in-process without requiring runtime NLTK corpus downloads.
- **Read-Only Filesystem**: When `VERCEL` is set, MoodLens automatically points Flask's `instance_path` and `NLTK_DATA` to `/tmp` so initialization never fails on Vercel's read-only deployment filesystem.
- **Database Tables**: `create_app()` runs `db.create_all()` on cold start with `pool_pre_ping=True` enabled for resilient serverless PostgreSQL connections.
