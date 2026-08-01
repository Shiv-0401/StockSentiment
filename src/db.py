"""
db.py

SQLite persistence for StockSentiment. Every /analyze run's summary
(ticker, date range, correlation results, prediction) is saved here so
/history can list past analyses. Raw headlines and price data are kept
separately on disk (data/raw/, data/cleaned/) — this table only stores
the lightweight summary needed for the history list.
"""

import os
import sqlite3
from contextlib import contextmanager

DB_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "data", "stocksentiment.db")
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    ticker TEXT NOT NULL,
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL,
    headline_count INTEGER NOT NULL,
    correlation_coefficient REAL,
    p_value REAL,
    latest_compound REAL NOT NULL,
    prediction_direction TEXT NOT NULL,
    prediction_confidence TEXT NOT NULL
);
"""


@contextmanager
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db():
    """Create the database file/table if they don't exist yet."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with get_connection() as conn:
        conn.execute(SCHEMA)
        conn.commit()


def save_analysis(
    *,
    ticker,
    start_date,
    end_date,
    headline_count,
    correlation_coefficient,
    p_value,
    latest_compound,
    prediction,
):
    """Persist one /analyze run's summary. `prediction` is the dict
    returned by correlator.predict_next_move(). Returns the new row's id."""
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO analyses (
                created_at, ticker, start_date, end_date, headline_count,
                correlation_coefficient, p_value, latest_compound,
                prediction_direction, prediction_confidence
            ) VALUES (datetime('now'), ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticker,
                start_date,
                end_date,
                headline_count,
                correlation_coefficient,
                p_value,
                latest_compound,
                prediction["direction"],
                prediction["confidence"],
            ),
        )
        conn.commit()
        return cursor.lastrowid


def list_analyses():
    """Return every past analysis, most recent first."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM analyses ORDER BY id DESC"
        ).fetchall()
        return [dict(row) for row in rows]
