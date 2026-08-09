"""
feature_builder.py

Builds the feature matrix used by model.py to train a real (if modest)
stock-movement predictor, combining:

  - Sentiment features: daily average headline sentiment, a 3-day rolling
    average of it, and day-over-day sentiment momentum.
  - Price/technical features: 5/10/20-day moving averages, daily returns,
    14-day RSI, volume change %, and 10-day price momentum.
  - Lag features: previous day's return, and the 3-day/5-day returns as
    of the previous close (so nothing at row t "sees" day t's own close
    twice).
  - Target: 1 if the next trading day's close is higher than today's
    close, else 0.

Sentiment only has real headline coverage going back a handful of days
(scraper.py pulls *current* news, not an archive), so most of the price
history has no matching headlines. Rather than silently biasing the
dataset to only the days that happen to have news, missing sentiment is
filled with 0 (neutral) — the model still gets the full price history to
learn technical patterns from, and picks up sentiment as a signal on the
days it's actually available.

Run directly to build and save data/cleaned/feature_matrix.csv:
    python3 src/feature_builder.py [TICKER ...]
"""

import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.prices import get_price_data, PriceFetchError
from src.scraper import scrape_ticker, ScraperError
from src.sentiment import analyze_headlines, aggregate_daily_sentiment

CLEANED_DATA_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "data", "cleaned")
)
FEATURE_MATRIX_PATH = os.path.join(CLEANED_DATA_DIR, "feature_matrix.csv")

DEFAULT_TICKERS = ["AAPL", "TSLA", "GOOGL", "MSFT", "AMZN", "NVDA"]
DEFAULT_HISTORY_YEARS = 2

FEATURE_COLUMNS = [
    # sentiment
    "sentiment_compound", "sentiment_roll3", "sentiment_momentum",
    # price / technical
    "ma_5", "ma_10", "ma_20", "daily_return", "rsi_14",
    "volume_change_pct", "price_momentum_10",
    # lag
    "lag_return_1", "lag_return_3", "lag_return_5",
]


def _rsi(close, period=14):
    """Wilder's RSI, computed from a series of closing prices."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    # A flat avg_loss of 0 means no down days in the window — max out RSI
    # instead of leaving a div-by-zero NaN/inf behind.
    rsi = rsi.where(avg_loss != 0, 100.0)
    return rsi


def _fetch_daily_sentiment(ticker):
    """Best-effort fetch of today's headline sentiment for `ticker`,
    aggregated to one row per date. Returns an empty DataFrame (not an
    error) if scraping fails — sentiment features are simply zero-filled
    downstream in that case."""
    try:
        headlines, _path = scrape_ticker(ticker)
    except ScraperError as exc:
        print(f"[feature_builder] sentiment scrape skipped for {ticker}: {exc}", file=sys.stderr)
        return pd.DataFrame(columns=["Date", "avg_compound"])

    scored = analyze_headlines(headlines)
    daily = aggregate_daily_sentiment(scored)
    daily_df = pd.DataFrame(daily)
    if daily_df.empty:
        return pd.DataFrame(columns=["Date", "avg_compound"])
    return daily_df.rename(columns={"date": "Date"})[["Date", "avg_compound"]]


def build_price_technical_features(price_df):
    """Compute the price/technical/lag columns (everything except
    sentiment and target) from a prices.py-shaped DataFrame."""
    df = price_df.sort_values("Date").reset_index(drop=True).copy()
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce")

    df["ma_5"] = df["Close"].rolling(5).mean()
    df["ma_10"] = df["Close"].rolling(10).mean()
    df["ma_20"] = df["Close"].rolling(20).mean()
    df["daily_return"] = df["Close"].pct_change()
    df["rsi_14"] = _rsi(df["Close"], period=14)
    df["volume_change_pct"] = df["Volume"].pct_change() * 100
    df["price_momentum_10"] = df["Close"].pct_change(10)

    df["lag_return_1"] = df["daily_return"].shift(1)
    df["lag_return_3"] = df["Close"].pct_change(3).shift(1)
    df["lag_return_5"] = df["Close"].pct_change(5).shift(1)

    return df


def attach_sentiment_features(df, sentiment_df):
    """Left-merge daily sentiment onto `df` (already carrying price/technical
    columns) and derive the rolling/momentum sentiment features. Missing
    sentiment (no headlines that day) is treated as neutral (0)."""
    merged = df.merge(sentiment_df, on="Date", how="left")
    merged["avg_compound"] = merged["avg_compound"].fillna(0.0)
    merged = merged.rename(columns={"avg_compound": "sentiment_compound"})

    merged["sentiment_roll3"] = merged["sentiment_compound"].rolling(3).mean()
    merged["sentiment_momentum"] = merged["sentiment_compound"] - merged["sentiment_compound"].shift(1)

    return merged


def add_target(df):
    """1 if tomorrow's close is higher than today's, else 0. The final
    row has no "tomorrow" yet and is dropped."""
    df = df.copy()
    next_close = df["Close"].shift(-1)
    df["target"] = (next_close > df["Close"]).astype(float)
    df.loc[next_close.isna(), "target"] = np.nan
    return df


def build_feature_matrix_for_ticker(ticker, start_date, end_date):
    """Build the full feature matrix for one ticker over [start_date, end_date).
    Returns a DataFrame with Date, Ticker, Close, the FEATURE_COLUMNS, and target."""
    price_df, _path = get_price_data(ticker, start_date, end_date)
    technical_df = build_price_technical_features(price_df)

    sentiment_df = _fetch_daily_sentiment(ticker)
    full_df = attach_sentiment_features(technical_df, sentiment_df)
    full_df = add_target(full_df)

    full_df.insert(1, "Ticker", ticker)

    keep_columns = ["Date", "Ticker", "Close"] + FEATURE_COLUMNS + ["target"]
    full_df = full_df[keep_columns]

    before = len(full_df)
    full_df = full_df.dropna(subset=FEATURE_COLUMNS + ["target"]).reset_index(drop=True)
    dropped = before - len(full_df)
    print(f"[feature_builder] {ticker}: {len(full_df)} usable rows ({dropped} dropped for warm-up/no-target)")

    return full_df


def build_latest_features(ticker, lookback_days=90):
    """
    Build a single feature row for the most recent trading day available
    for `ticker` — used by the /predict route to score "today". Needs a
    rolling window of recent price history (for the 20-day MA, RSI, etc.)
    even though only the last row is returned.

    Returns a 1-row DataFrame with Date, Close, and FEATURE_COLUMNS, or
    an empty DataFrame if there isn't enough recent price history to
    compute the full feature set yet.
    """
    end_date = datetime.now(timezone.utc).date() + timedelta(days=1)
    start_date = end_date - timedelta(days=lookback_days)

    price_df, _path = get_price_data(ticker, start_date.isoformat(), end_date.isoformat())
    technical_df = build_price_technical_features(price_df)

    sentiment_df = _fetch_daily_sentiment(ticker)
    full_df = attach_sentiment_features(technical_df, sentiment_df)

    full_df = full_df.dropna(subset=FEATURE_COLUMNS)
    if full_df.empty:
        return full_df

    latest = full_df.iloc[[-1]][["Date", "Close"] + FEATURE_COLUMNS].reset_index(drop=True)
    return latest


def build_feature_matrix(tickers=None, years=DEFAULT_HISTORY_YEARS, save=True):
    """Build (and by default save) the combined multi-ticker feature matrix."""
    tickers = tickers or DEFAULT_TICKERS

    end_date = datetime.now(timezone.utc).date()
    start_date = end_date - timedelta(days=365 * years)

    frames = []
    for ticker in tickers:
        try:
            frames.append(
                build_feature_matrix_for_ticker(
                    ticker, start_date.isoformat(), end_date.isoformat()
                )
            )
        except PriceFetchError as exc:
            print(f"[feature_builder] skipping {ticker}: {exc}", file=sys.stderr)

    if not frames:
        raise RuntimeError("No tickers produced usable feature rows.")

    matrix = pd.concat(frames, ignore_index=True)
    matrix = matrix.sort_values(["Date", "Ticker"]).reset_index(drop=True)

    if save:
        os.makedirs(CLEANED_DATA_DIR, exist_ok=True)
        matrix.to_csv(FEATURE_MATRIX_PATH, index=False)
        print(f"[feature_builder] saved {len(matrix)} rows to {FEATURE_MATRIX_PATH}")

    return matrix


if __name__ == "__main__":
    requested_tickers = sys.argv[1:] or DEFAULT_TICKERS
    build_feature_matrix(requested_tickers)
