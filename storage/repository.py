"""Data-access layer for the SQLite case store."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import pandas as pd

import settings


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Repository:
    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path or settings.DATABASE_FILE)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.executescript(settings.SCHEMA_FILE.read_text())

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        try:
            yield con
            con.commit()
        finally:
            con.close()

    # ------------------------------------------------------------ scans
    def save_scan(self, report) -> int:
        obs = report.observation
        payload = report.to_dict()
        payload.pop("scan_id", None)
        with self._connect() as con:
            cur = con.execute(
                """INSERT INTO scans (scanned_at, channel, sender, sender_domain, subject, message,
                   fingerprint, verdict, leaning, risk_score, confidence, p_safe, p_spam, p_phishing,
                   model_name, report_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (_now(), obs.channel, obs.sender, obs.sender_domain, obs.subject, obs.raw,
                 obs.fingerprint, report.verdict, report.leaning, report.risk_score,
                 report.confidence, report.posterior["safe"], report.posterior["spam"],
                 report.posterior["phishing"], report.trace[3].detail.get("model", ""),
                 json.dumps(payload, default=str)))
            scan_id = int(cur.lastrowid)
            con.executemany(
                "INSERT OR IGNORE INTO scan_indicators VALUES (?,?,?,?,?,?)",
                [(scan_id, h.id, h.supports, h.severity, h.weight, h.evidence) for h in report.hits])
        return scan_id

    def get_scan(self, scan_id: int) -> dict | None:
        with self._connect() as con:
            row = con.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
        return dict(row) if row else None

    def scans(self, search: str = "", verdicts: list[str] | None = None,
              channel: str | None = None, reviewed: str | None = None, limit: int | None = None) -> pd.DataFrame:
        sql = ["SELECT id, scanned_at, channel, sender, subject, message, verdict, leaning, risk_score,"
               " confidence, p_safe, p_spam, p_phishing, user_label, feedback_note FROM scans WHERE 1=1"]
        args: list = []
        if search:
            sql.append("AND (message LIKE ? OR sender LIKE ? OR subject LIKE ?)")
            args += [f"%{search}%"] * 3
        if verdicts:
            sql.append(f"AND verdict IN ({','.join('?' * len(verdicts))})")
            args += verdicts
        if channel:
            sql.append("AND channel = ?")
            args.append(channel)
        if reviewed == "yes":
            sql.append("AND user_label IS NOT NULL")
        elif reviewed == "no":
            sql.append("AND user_label IS NULL")
        sql.append("ORDER BY id DESC")
        if limit:
            sql.append(f"LIMIT {int(limit)}")
        with self._connect() as con:
            return pd.read_sql_query(" ".join(sql), con, params=args)

    def indicator_counts(self) -> pd.DataFrame:
        with self._connect() as con:
            return pd.read_sql_query(
                "SELECT indicator_id, supports, severity, COUNT(*) AS n FROM scan_indicators "
                "GROUP BY indicator_id ORDER BY n DESC", con)

    def count(self) -> int:
        with self._connect() as con:
            return int(con.execute("SELECT COUNT(*) FROM scans").fetchone()[0])

    def delete_scans(self, ids: list[int]) -> int:
        if not ids:
            return 0
        with self._connect() as con:
            cur = con.execute(f"DELETE FROM scans WHERE id IN ({','.join('?' * len(ids))})", ids)
            return cur.rowcount

    def clear_scans(self) -> None:
        with self._connect() as con:
            con.execute("DELETE FROM scans")

    # ------------------------------------------------------------ feedback
    def record_feedback(self, scan_id: int, label: str, note: str = "") -> None:
        if label not in settings.LABELS:
            raise ValueError(f"unknown label {label!r}")
        with self._connect() as con:
            con.execute("UPDATE scans SET user_label = ?, feedback_note = ?, feedback_at = ? WHERE id = ?",
                        (label, note, _now(), scan_id))

    def correction_for(self, fingerprint: str) -> dict | None:
        with self._connect() as con:
            row = con.execute("SELECT id, user_label, feedback_at FROM scans WHERE fingerprint = ? "
                              "AND user_label IS NOT NULL ORDER BY feedback_at DESC LIMIT 1",
                              (fingerprint,)).fetchone()
        return dict(row) if row else None

    def sender_history(self, sender: str) -> dict:
        if not sender:
            return {"scans": 0}
        with self._connect() as con:
            row = con.execute(
                """SELECT COUNT(*) AS scans,
                          SUM(verdict = 'phishing') AS phishing,
                          SUM(verdict = 'spam') AS spam,
                          SUM(user_label = 'phishing') AS confirmed_phishing,
                          SUM(user_label = 'safe') AS confirmed_safe
                   FROM scans WHERE sender = ? COLLATE NOCASE""", (sender,)).fetchone()
        return {k: int(row[k] or 0) for k in row.keys()}

    def feedback_examples(self) -> pd.DataFrame:
        with self._connect() as con:
            return pd.read_sql_query(
                "SELECT channel, sender, message AS text, user_label AS label FROM scans "
                "WHERE user_label IS NOT NULL", con)

    # ------------------------------------------------------------ watchlist
    def add_watch(self, entry: str, list_type: str, note: str = "") -> None:
        entry = entry.strip()
        if not entry:
            raise ValueError("entry is empty")
        with self._connect() as con:
            con.execute("INSERT INTO watchlist (entry, list_type, note, added_at) VALUES (?,?,?,?) "
                        "ON CONFLICT(entry) DO UPDATE SET list_type = excluded.list_type, note = excluded.note",
                        (entry, list_type, note, _now()))

    def remove_watch(self, entry_id: int) -> None:
        with self._connect() as con:
            con.execute("DELETE FROM watchlist WHERE id = ?", (entry_id,))

    def watchlist(self) -> pd.DataFrame:
        with self._connect() as con:
            return pd.read_sql_query("SELECT * FROM watchlist ORDER BY list_type, entry", con)

    def watch_status(self, sender: str, domains: list[str]) -> tuple[str, str] | None:
        """('trusted'|'blocked', matching entry) for the sender or any of its domains."""
        keys = [k for k in [sender, *domains] if k]
        if not keys:
            return None
        with self._connect() as con:
            row = con.execute(
                f"SELECT entry, list_type FROM watchlist WHERE entry IN ({','.join('?' * len(keys))}) "
                "COLLATE NOCASE ORDER BY list_type = 'blocked' DESC LIMIT 1", keys).fetchone()
        return (row["list_type"], row["entry"]) if row else None
