"""
prices.py

Fetches historical daily OHLCV price data for a ticker over a date range
using yfinance, and saves it to data/cleaned/ as CSV so it can be reused
without re-hitting Yahoo Finance for the same request.
"""

import os

import pandas as pd
import yfinance as yf

CLEANED_DATA_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "data", "cleaned")
)


class PriceFetchError(Exception):
    """Raised when historical price data can't be retrieved for a ticker."""


def fetch_prices(ticker, start_date, end_date):
    """
    Download daily OHLCV data for `ticker` between `start_date` and
    `end_date` (both "YYYY-MM-DD" strings, end_date exclusive per
    yfinance convention). Returns a pandas DataFrame indexed by date
    with a "Date" column added, or raises PriceFetchError if nothing
    came back.
    """
    ticker = (ticker or "").strip().upper()
    if not ticker:
        raise PriceFetchError("A ticker symbol is required.")

    try:
        df = yf.download(
            ticker,
            start=start_date,
            end=end_date,
            progress=False,
            auto_adjust=True,
        )
    except Exception as exc:  # yfinance can raise a variety of network/parse errors
        raise PriceFetchError(f"Could not fetch price data for {ticker}: {exc}") from exc

    if df is None or df.empty:
        raise PriceFetchError(
            f"No price data found for {ticker} between {start_date} and {end_date}."
        )

    # yfinance returns a MultiIndex column header when given a single
    # ticker in newer versions — flatten it back to plain column names.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
    return df


def save_prices(df, ticker, start_date, end_date):
    """Save a price DataFrame to data/cleaned/<TICKER>_<start>_<end>.csv.
    Returns the path written to."""
    os.makedirs(CLEANED_DATA_DIR, exist_ok=True)
    ticker = (ticker or "").strip().upper()
    filename = f"{ticker}_{start_date}_{end_date}.csv"
    path = os.path.join(CLEANED_DATA_DIR, filename)
    df.to_csv(path, index=False)
    return path


def get_price_data(ticker, start_date, end_date):
    """Convenience entry point: fetch and save price data in one call.
    Returns (dataframe, saved_path)."""
    df = fetch_prices(ticker, start_date, end_date)
    saved_path = save_prices(df, ticker, start_date, end_date)
    return df, saved_path


if __name__ == "__main__":
    import sys

    symbol = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    start = sys.argv[2] if len(sys.argv) > 2 else "2024-01-01"
    end = sys.argv[3] if len(sys.argv) > 3 else "2024-02-01"
    prices, saved_to = get_price_data(symbol, start, end)
    print(f"Fetched {len(prices)} rows for {symbol}, saved to {saved_to}")
