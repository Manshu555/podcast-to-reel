-- Landscape to Reel — SQLite schema (approach.md section 8).
-- Single-user, file-based store at data/app.db.

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS jobs (
    id           TEXT PRIMARY KEY,
    source_path  TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'queued',
    created_at   TEXT NOT NULL DEFAULT (datetime('now')),
    params_json  TEXT NOT NULL DEFAULT '{}',
    error        TEXT
);

CREATE TABLE IF NOT EXISTS clips (
    id              TEXT PRIMARY KEY,
    job_id          TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    start           REAL NOT NULL,
    end             REAL NOT NULL,
    speaker         TEXT,
    transcript      TEXT,
    clip_type       TEXT,
    title           TEXT,
    hook            TEXT,
    description     TEXT,
    hashtags_json   TEXT NOT NULL DEFAULT '[]',
    score           REAL NOT NULL DEFAULT 0,
    predicted_json  TEXT NOT NULL DEFAULT '{}',
    file_path       TEXT,
    thumb_path      TEXT,
    status          TEXT NOT NULL DEFAULT 'candidate'
);

CREATE TABLE IF NOT EXISTS feedback (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    clip_id      TEXT NOT NULL REFERENCES clips(id) ON DELETE CASCADE,
    user_rating  INTEGER,
    kept         INTEGER,
    edited_title TEXT,
    notes        TEXT,
    created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS metrics (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    clip_id       TEXT NOT NULL REFERENCES clips(id) ON DELETE CASCADE,
    platform      TEXT NOT NULL,
    views         INTEGER,
    retention_pct REAL,
    likes         INTEGER,
    shares        INTEGER,
    comments      INTEGER,
    entered_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS features (
    clip_id      TEXT PRIMARY KEY REFERENCES clips(id) ON DELETE CASCADE,
    feature_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_clips_job ON clips(job_id);
CREATE INDEX IF NOT EXISTS idx_feedback_clip ON feedback(clip_id);
CREATE INDEX IF NOT EXISTS idx_metrics_clip ON metrics(clip_id);
