"""SQLite storage for the dashboard backend (one file, no server needed)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS transformers (id TEXT PRIMARY KEY, lat REAL, lon REAL);
CREATE TABLE IF NOT EXISTS segments (id TEXT PRIMARY KEY, transformer_id TEXT, path TEXT);
CREATE TABLE IF NOT EXISTS houses (
    id TEXT PRIMARY KEY, segment_id TEXT, transformer_id TEXT, lat REAL, lon REAL,
    sanctioned_kw REAL DEFAULT 2.0, truth TEXT, gj_entitlement REAL);
CREATE TABLE IF NOT EXISTS readings (house_id TEXT, day TEXT, kwh REAL, PRIMARY KEY (house_id, day));
CREATE TABLE IF NOT EXISTS feeder_readings (segment_id TEXT, day TEXT, kwh REAL, PRIMARY KEY (segment_id, day));
CREATE TABLE IF NOT EXISTS segment_status (
    segment_id TEXT, day TEXT, loss_ratio REAL, state INTEGER, PRIMARY KEY (segment_id, day));
CREATE TABLE IF NOT EXISTS house_scores (
    house_id TEXT, day TEXT, ml_prob REAL, fused REAL, risk TEXT, theft_group TEXT, reasons TEXT,
    PRIMARY KEY (house_id, day));
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, house_id TEXT, segment_id TEXT, transformer_id TEXT,
    opened_day TEXT, last_day TEXT, risk TEXT, score REAL, theft_group TEXT, reasons TEXT,
    status TEXT DEFAULT 'open', UNIQUE (kind, house_id, segment_id, opened_day));
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT, alert_id INTEGER, username TEXT, verdict TEXT, note TEXT, ts TEXT);
CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY, pw_hash TEXT, role TEXT, display_name TEXT, house_id TEXT, zone TEXT);
CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT, title TEXT, body TEXT, link TEXT, day TEXT,
    ts TEXT, read INTEGER DEFAULT 0, kind TEXT);
CREATE TABLE IF NOT EXISTS tips (
    id INTEGER PRIMARY KEY AUTOINCREMENT, reporter TEXT, house_id TEXT, description TEXT, lat REAL, lon REAL, ts TEXT);
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX IF NOT EXISTS idx_read_day ON readings(day);
CREATE INDEX IF NOT EXISTS idx_alert_status ON alerts(status);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(path), check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    cols = {r[1] for r in con.execute("PRAGMA table_info(feedback)")}
    if "day" not in cols:  # older databases: the simulated day of the verdict
        con.execute("ALTER TABLE feedback ADD COLUMN day TEXT")
    return con


def get_kv(con: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    row = con.execute("SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_kv(con: sqlite3.Connection, key: str, value) -> None:
    con.execute("INSERT INTO kv(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, str(value)))
