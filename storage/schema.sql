-- ScamSense case store (SQLite)

CREATE TABLE IF NOT EXISTS scans (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    scanned_at      TEXT    NOT NULL,                 -- ISO-8601, UTC
    channel         TEXT    NOT NULL,                 -- email | sms
    sender          TEXT    NOT NULL DEFAULT '',
    sender_domain   TEXT    NOT NULL DEFAULT '',
    subject         TEXT    NOT NULL DEFAULT '',
    message         TEXT    NOT NULL,
    fingerprint     TEXT    NOT NULL,
    verdict         TEXT    NOT NULL,                 -- safe | spam | phishing | review | insufficient
    leaning         TEXT    NOT NULL,
    risk_score      INTEGER NOT NULL,
    confidence      REAL    NOT NULL,
    p_safe          REAL    NOT NULL,
    p_spam          REAL    NOT NULL,
    p_phishing      REAL    NOT NULL,
    model_name      TEXT    NOT NULL,
    report_json     TEXT    NOT NULL,                 -- full report incl. reasoning trace
    user_label      TEXT,                             -- feedback: safe | spam | phishing
    feedback_note   TEXT,
    feedback_at     TEXT
);
CREATE INDEX IF NOT EXISTS ix_scans_fingerprint ON scans (fingerprint);
CREATE INDEX IF NOT EXISTS ix_scans_sender ON scans (sender);
CREATE INDEX IF NOT EXISTS ix_scans_time ON scans (scanned_at);

CREATE TABLE IF NOT EXISTS scan_indicators (
    scan_id       INTEGER NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    indicator_id  TEXT    NOT NULL,
    supports      TEXT    NOT NULL,
    severity      TEXT    NOT NULL,
    weight        REAL    NOT NULL,
    evidence      TEXT    NOT NULL DEFAULT '',
    PRIMARY KEY (scan_id, indicator_id)
);

CREATE TABLE IF NOT EXISTS watchlist (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    entry       TEXT NOT NULL UNIQUE COLLATE NOCASE,  -- sender address, phone, header or domain
    list_type   TEXT NOT NULL CHECK (list_type IN ('trusted', 'blocked')),
    note        TEXT NOT NULL DEFAULT '',
    added_at    TEXT NOT NULL
);
