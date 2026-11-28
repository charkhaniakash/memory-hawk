"""SQLite storage for the memory system.

This module owns the schema and reset lifecycle only. Message ingestion,
retrieval and the action loop live in memory.py.

Fact keys use a stable, human-readable form:

    subject_key|predicate|qualifier=value

Examples:
    person:arjun|gym_time|scope=weekday
    project:reconciliation|deadline|phase=migration
    event:evt_dentist|start_time|slot=current

The database is in-memory by default. Set MEMORY_DB_PATH to use a file while
debugging locally.
"""
from __future__ import annotations

import os
import sqlite3
import threading

SCHEMA_VERSION = 1

SCHEMA = """
PRAGMA user_version = 1;

-- reset() must wipe a file-backed database too, not just a fresh :memory: one.
DROP TABLE IF EXISTS facts;
DROP TABLE IF EXISTS objects;
DROP TABLE IF EXISTS forget_rules;
DROP TABLE IF EXISTS units;
DROP TABLE IF EXISTS entities;
DROP TABLE IF EXISTS messages;
DROP TABLE IF EXISTS search_fts;

CREATE TABLE IF NOT EXISTS messages (
    message_id      TEXT PRIMARY KEY,
    ingest_seq      INTEGER NOT NULL UNIQUE,
    ts_utc          INTEGER NOT NULL,
    ts_iso          TEXT NOT NULL,
    local_date      TEXT NOT NULL,
    tz_offset       TEXT NOT NULL,
    type            TEXT NOT NULL,
    source          TEXT,
    op              TEXT,
    raw_json        TEXT NOT NULL,
    processed_at    INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_ts ON messages(ts_utc);

CREATE TABLE IF NOT EXISTS units (
    unit_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id      TEXT NOT NULL REFERENCES messages(message_id) ON DELETE CASCADE,
    unit_index      INTEGER NOT NULL,
    role            TEXT NOT NULL,
    speaker_key     TEXT,
    kind            TEXT NOT NULL,
    text            TEXT,
    conversation_id TEXT,
    thread_id       TEXT,
    trust_level     TEXT NOT NULL,
    ts_utc          INTEGER NOT NULL,
    forgotten       INTEGER NOT NULL DEFAULT 0,
    UNIQUE(message_id, unit_index, kind)
);

CREATE INDEX IF NOT EXISTS idx_units_message ON units(message_id);
CREATE INDEX IF NOT EXISTS idx_units_ts ON units(ts_utc);

CREATE TABLE IF NOT EXISTS entities (
    entity_key      TEXT PRIMARY KEY,
    entity_type     TEXT NOT NULL,
    name            TEXT NOT NULL,
    aliases_json    TEXT NOT NULL DEFAULT '[]',
    attributes_json TEXT NOT NULL DEFAULT '{}',
    status          TEXT NOT NULL DEFAULT 'active',
    source_message_id TEXT REFERENCES messages(message_id) ON DELETE SET NULL,
    created_at      INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS facts (
    fact_id           TEXT PRIMARY KEY,
    fact_key          TEXT NOT NULL,
    subject_key       TEXT NOT NULL,
    predicate         TEXT NOT NULL,
    qualifier         TEXT,
    value_text        TEXT,
    value_json        TEXT,
    valid_from_utc    INTEGER NOT NULL,
    valid_to_utc      INTEGER,
    observed_at_utc   INTEGER NOT NULL,
    source_message_id TEXT REFERENCES messages(message_id) ON DELETE CASCADE,
    source_unit_id    INTEGER REFERENCES units(unit_id) ON DELETE SET NULL,
    source_quote      TEXT,
    evidence_json     TEXT,
    fact_type         TEXT NOT NULL DEFAULT 'attribute',
    asserted_by       TEXT NOT NULL DEFAULT 'user',
    trust_level       TEXT NOT NULL DEFAULT 'user_direct',
    confidence        REAL NOT NULL DEFAULT 1.0,
    status            TEXT NOT NULL DEFAULT 'active',
    supersedes_id     TEXT,
    superseded_by_id  TEXT,
    sensitivity       TEXT NOT NULL DEFAULT 'normal',
    created_at        INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_facts_key ON facts(fact_key, valid_to_utc, status);
CREATE INDEX IF NOT EXISTS idx_facts_subject ON facts(subject_key, predicate);
CREATE INDEX IF NOT EXISTS idx_facts_valid ON facts(valid_from_utc, valid_to_utc);
CREATE INDEX IF NOT EXISTS idx_facts_source ON facts(source_message_id);

CREATE TABLE IF NOT EXISTS objects (
    object_id         TEXT PRIMARY KEY,
    object_key        TEXT NOT NULL,
    object_type       TEXT NOT NULL,
    external_key      TEXT,
    title             TEXT,
    status            TEXT NOT NULL DEFAULT 'active',
    start_utc         INTEGER,
    end_utc           INTEGER,
    due_utc           INTEGER,
    data_json         TEXT NOT NULL DEFAULT '{}',
    valid_from_utc    INTEGER NOT NULL,
    valid_to_utc      INTEGER,
    observed_at_utc   INTEGER NOT NULL,
    source_message_id TEXT REFERENCES messages(message_id) ON DELETE CASCADE,
    source_unit_id    INTEGER REFERENCES units(unit_id) ON DELETE SET NULL,
    source_quote      TEXT,
    supersedes_id     TEXT,
    superseded_by_id  TEXT,
    forgotten         INTEGER NOT NULL DEFAULT 0,
    created_at        INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_objects_key ON objects(object_key, valid_to_utc, status);
CREATE INDEX IF NOT EXISTS idx_objects_time ON objects(object_type, start_utc, end_utc);
CREATE INDEX IF NOT EXISTS idx_objects_due ON objects(object_type, due_utc);
CREATE INDEX IF NOT EXISTS idx_objects_source ON objects(source_message_id);

CREATE TABLE IF NOT EXISTS forget_rules (
    rule_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    source_message_id TEXT REFERENCES messages(message_id) ON DELETE SET NULL,
    target_type       TEXT NOT NULL,
    target_key        TEXT,
    term              TEXT,
    active            INTEGER NOT NULL DEFAULT 1,
    created_at        INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_forget_active ON forget_rules(active);
CREATE INDEX IF NOT EXISTS idx_forget_term ON forget_rules(term);

CREATE VIRTUAL TABLE IF NOT EXISTS search_fts USING fts5(
    doc_type UNINDEXED,
    ref_id UNINDEXED,
    text,
    entity_keys,
    ts_utc UNINDEXED,
    tokenize = 'unicode61 remove_diacritics 2'
);
"""


class MemoryStore:
    """One SQLite connection plus the schema/reset lifecycle.

    Evaluation sends one request at a time, but the HTTP server is threaded, so
    the connection is guarded by a re-entrant lock.
    """

    def __init__(self, path: str | None = None) -> None:
        self.path = path or os.environ.get("MEMORY_DB_PATH", ":memory:")
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self.reset()

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("store is not initialized; call reset() first")
        return self._conn

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    def reset(self) -> None:
        """Close any existing database and create a clean schema."""
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

            conn = sqlite3.connect(self.path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = 5000")
            conn.execute("PRAGMA synchronous = NORMAL")
            if self.path != ":memory:":
                conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(SCHEMA)
            conn.commit()
            self._conn = conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
