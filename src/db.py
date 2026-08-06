"""
db.py

SQLite persistence for StockSentiment. Every /analyze run's summary
(ticker, date range, correlation results, prediction) is saved here so
/history can list past analyses. Raw headlines and price data are kept
separately on disk (data/raw/, data/cleaned/) — this table only stores
the lightweight summary needed for the history list.

Each saved analysis also records a forward-looking prediction (the
direction sentiment implies for the trading day after `latest_date`).
That prediction can't be graded until a later run pulls price data that
covers the following trading day — `resolve_pending_predictions()` does
that grading opportunistically whenever fresh price data comes in for a
ticker with unresolved predictions. The accuracy tracker (/accuracy,
and the stats card on /history) is built on top of the resolved rows.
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
    prediction_confidence TEXT NOT NULL,
    latest_date TEXT,
    latest_close REAL,
    target_date TEXT,
    actual_close REAL,
    actual_direction TEXT,
    resolved INTEGER NOT NULL DEFAULT 0
);
"""

# Columns added after the original release — applied with ALTER TABLE so
# existing databases pick them up without losing prior history.
_MIGRATION_COLUMNS = [
    ("latest_date", "TEXT"),
    ("latest_close", "REAL"),
    ("target_date", "TEXT"),
    ("actual_close", "REAL"),
    ("actual_direction", "TEXT"),
    ("resolved", "INTEGER NOT NULL DEFAULT 0"),
]


@contextmanager
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db():
    """Create the database file/table if they don't exist yet, and apply
    any column migrations needed on a database created by an older version."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with get_connection() as conn:
        conn.execute(SCHEMA)
        existing_columns = {row["name"] for row in conn.execute("PRAGMA table_info(analyses)")}
        for column_name, column_type in _MIGRATION_COLUMNS:
            if column_name not in existing_columns:
                conn.execute(f"ALTER TABLE analyses ADD COLUMN {column_name} {column_type}")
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
    latest_date=None,
    latest_close=None,
):
    """Persist one /analyze run's summary. `prediction` is the dict
    returned by correlator.predict_next_move(). `latest_date`/`latest_close`
    are the date/close the prediction is forward-looking from, and are
    what resolve_pending_predictions() later grades against. Returns the
    new row's id."""
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO analyses (
                created_at, ticker, start_date, end_date, headline_count,
                correlation_coefficient, p_value, latest_compound,
                prediction_direction, prediction_confidence,
                latest_date, latest_close
            ) VALUES (datetime('now'), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                latest_date,
                latest_close,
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


def resolve_pending_predictions(ticker, price_df):
    """
    Grade any unresolved predictions for `ticker` against `price_df` (a
    prices.py-shaped DataFrame with "Date"/"Close" columns), opportunistically,
    using whatever price data happens to be on hand from the current run.

    For each unresolved row, finds the earliest date in `price_df` strictly
    after that row's `latest_date` — the first trading day the prediction
    was actually about — and compares its close to `latest_close` to derive
    the actual direction ("up"/"down"/"flat"). Rows for which no later date
    is available yet (prediction is still pending) are left untouched.

    Returns the number of rows resolved.
    """
    if price_df is None or price_df.empty:
        return 0

    future_rows = price_df[["Date", "Close"]].dropna().sort_values("Date")

    with get_connection() as conn:
        pending = conn.execute(
            """
            SELECT id, latest_date, latest_close FROM analyses
            WHERE ticker = ? AND resolved = 0 AND latest_date IS NOT NULL AND latest_close IS NOT NULL
            """,
            (ticker,),
        ).fetchall()

        resolved_count = 0
        for row in pending:
            candidates = future_rows[future_rows["Date"] > row["latest_date"]]
            if candidates.empty:
                continue

            target_row = candidates.iloc[0]
            target_date = target_row["Date"]
            actual_close = float(target_row["Close"])
            latest_close = row["latest_close"]

            if actual_close > latest_close:
                actual_direction = "up"
            elif actual_close < latest_close:
                actual_direction = "down"
            else:
                actual_direction = "flat"

            conn.execute(
                """
                UPDATE analyses
                SET target_date = ?, actual_close = ?, actual_direction = ?, resolved = 1
                WHERE id = ?
                """,
                (target_date, actual_close, actual_direction, row["id"]),
            )
            resolved_count += 1

        conn.commit()
        return resolved_count


def get_accuracy_stats():
    """
    Summarize prediction accuracy across every resolved analysis: how
    often `prediction_direction` matched `actual_direction`. Predictions
    of "neutral" aren't a directional call, so they're excluded from the
    accuracy percentage (shown separately as skipped).

    Returns:
        {
            "overall": {"total": int, "correct": int, "accuracy_pct": float | None},
            "by_ticker": [
                {"ticker": str, "total": int, "correct": int, "accuracy_pct": float | None},
                ...
            ],  # sorted by ticker
        }
    """
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT ticker, prediction_direction, actual_direction FROM analyses
            WHERE resolved = 1 AND prediction_direction IN ('up', 'down')
            """
        ).fetchall()

    def _summarize(rows):
        total = len(rows)
        correct = sum(1 for r in rows if r["prediction_direction"] == r["actual_direction"])
        accuracy_pct = round(100 * correct / total, 1) if total else None
        return total, correct, accuracy_pct

    overall_total, overall_correct, overall_pct = _summarize(rows)

    by_ticker_rows = {}
    for row in rows:
        by_ticker_rows.setdefault(row["ticker"], []).append(row)

    by_ticker = []
    for ticker in sorted(by_ticker_rows):
        total, correct, accuracy_pct = _summarize(by_ticker_rows[ticker])
        by_ticker.append({
            "ticker": ticker,
            "total": total,
            "correct": correct,
            "accuracy_pct": accuracy_pct,
        })

    return {
        "overall": {"total": overall_total, "correct": overall_correct, "accuracy_pct": overall_pct},
        "by_ticker": by_ticker,
    }
