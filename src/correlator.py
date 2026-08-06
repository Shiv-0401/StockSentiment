"""
correlator.py

Ties daily aggregated sentiment (from sentiment.aggregate_daily_sentiment)
to next-day stock price movement (from prices.get_price_data): merges the
two series by date, computes the Pearson correlation coefficient between
same-day sentiment and the following day's price return, and summarizes
which sentiment patterns tended to precede up days vs. down days.

This is a simple, transparent statistical analysis — not a trading
model. A handful of headlines a day is a small sample, so correlation
coefficients here should be read as exploratory, not predictive fact.
"""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr


class CorrelationError(Exception):
    """Raised when there isn't enough overlapping data to correlate."""


def _build_merged_frame(daily_sentiment, price_df):
    """
    Join daily sentiment averages with price data on date, and add the
    derived columns needed for correlation: each day's own return
    (pct_change) and the *following* day's return/direction.
    """
    sentiment_df = pd.DataFrame(daily_sentiment)
    if sentiment_df.empty:
        raise CorrelationError("No sentiment data to correlate.")
    # sentiment.aggregate_daily_sentiment() keys its rows "date" (lowercase);
    # prices.py's DataFrame uses "Date" — align them before merging.
    sentiment_df = sentiment_df.rename(columns={"date": "Date"})

    prices = price_df.copy()
    prices["Close"] = pd.to_numeric(prices["Close"], errors="coerce")
    prices = prices.sort_values("Date").reset_index(drop=True)

    prices["pct_change"] = prices["Close"].pct_change()
    prices["next_close"] = prices["Close"].shift(-1)
    prices["next_day_return"] = (prices["next_close"] - prices["Close"]) / prices["Close"]
    prices["next_day_direction"] = np.sign(prices["next_day_return"])

    merged = pd.merge(sentiment_df, prices, on="Date", how="inner")
    return merged


def correlate_sentiment_with_price(daily_sentiment, price_df):
    """
    Correlate daily average sentiment with next-day price movement.

    Returns:
        {
            "merged": pandas.DataFrame,       # one row per overlapping day
            "correlation_coefficient": float | None,
            "p_value": float | None,
            "sample_size": int,
            "avg_sentiment_before_up": float | None,
            "avg_sentiment_before_down": float | None,
            "latest_compound": float,
            "latest_date": str,
            "latest_close": float,
        }
    `correlation_coefficient`/`p_value` are None when there isn't enough
    overlapping, non-constant data to compute a meaningful Pearson r.
    """
    merged = _build_merged_frame(daily_sentiment, price_df)
    if merged.empty:
        raise CorrelationError(
            "No overlapping dates between the scraped headlines and the requested price "
            "range — headline sources typically only return the last few days of news, so "
            "try a date range that includes those recent dates."
        )

    # The most recent trading day doesn't have a "next day" yet, so it's
    # excluded from the correlation itself but still used as the basis
    # for today's forward-looking prediction.
    scored_rows = merged.dropna(subset=["next_day_return"])

    correlation_coefficient = None
    p_value = None
    if len(scored_rows) >= 3 and scored_rows["avg_compound"].nunique() > 1:
        correlation_coefficient, p_value = pearsonr(
            scored_rows["avg_compound"], scored_rows["next_day_return"]
        )
        correlation_coefficient = round(float(correlation_coefficient), 4)
        p_value = round(float(p_value), 4)

    up_days = scored_rows[scored_rows["next_day_direction"] > 0]
    down_days = scored_rows[scored_rows["next_day_direction"] < 0]

    avg_sentiment_before_up = round(float(up_days["avg_compound"].mean()), 4) if len(up_days) else None
    avg_sentiment_before_down = round(float(down_days["avg_compound"].mean()), 4) if len(down_days) else None

    latest_row = merged.sort_values("Date").iloc[-1]

    return {
        "merged": merged,
        "correlation_coefficient": correlation_coefficient,
        "p_value": p_value,
        "sample_size": len(scored_rows),
        "avg_sentiment_before_up": avg_sentiment_before_up,
        "avg_sentiment_before_down": avg_sentiment_before_down,
        "latest_compound": round(float(latest_row["avg_compound"]), 4),
        "latest_date": latest_row["Date"],
        "latest_close": round(float(latest_row["Close"]), 4),
    }


def predict_next_move(latest_compound, correlation_coefficient):
    """
    A simple, rule-based directional read on the *next* trading day,
    based on the latest sentiment reading and whether sentiment has
    historically moved with or against next-day returns for this ticker.

    Returns {"direction": "up" | "down" | "neutral", "confidence": "low" | "medium" | "high"}.
    This is a heuristic for display purposes, not a financial recommendation.
    """
    if correlation_coefficient is None or abs(latest_compound) < 0.05:
        return {"direction": "neutral", "confidence": "low"}

    # If sentiment and next-day return have historically moved together
    # (positive correlation), a positive reading today points up; if
    # they've moved inversely, the same positive reading points down.
    signal = latest_compound * (1 if correlation_coefficient >= 0 else -1)
    direction = "up" if signal > 0 else "down"

    strength = abs(correlation_coefficient)
    if strength >= 0.5:
        confidence = "high"
    elif strength >= 0.2:
        confidence = "medium"
    else:
        confidence = "low"

    return {"direction": direction, "confidence": confidence}
