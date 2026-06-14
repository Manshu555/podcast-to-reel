"""Thin SQLite access helpers (no ORM — stdlib sqlite3 is plenty for one user)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from ltr.config import get_settings

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    """Open a connection with row access by column name and FKs enabled."""
    path = db_path or get_settings().db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: Path | None = None) -> None:
    """Create tables from schema.sql if they don't exist."""
    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with connect(db_path) as conn:
        conn.executescript(sql)
        conn.commit()
