"""
app.py

Flask web interface for StockSentiment. Lets a user enter a stock ticker
and a date range, then runs the full pipeline:

    scrape headlines -> score sentiment (VADER + TextBlob)
    -> fetch historical prices -> correlate sentiment with next-day
    price movement -> render charts + a directional prediction

Every run's summary is saved to SQLite so /history can list past runs.
"""

import os
import sys

from flask import Flask, render_template, request

# Allow importing from the sibling src/ package regardless of the
# directory this app is launched from.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.scraper import scrape_ticker, ScraperError
from src.sentiment import analyze_headlines, aggregate_daily_sentiment
from src.prices import get_price_data, PriceFetchError
from src.correlator import correlate_sentiment_with_price, predict_next_move, CorrelationError
from src.visualizer import plot_sentiment_vs_price, plot_correlation_heatmap, plot_sentiment_distribution
from src import db

app = Flask(__name__)

db.init_db()

EXAMPLE_TICKERS = ["AAPL", "TSLA", "GOOGL", "MSFT", "AMZN", "NVDA"]


def _run_pipeline(ticker, start_date, end_date):
    """
    Run the full scrape -> sentiment -> price -> correlate pipeline for
    one ticker/date-range combination. Returns the dict of template
    variables for results.html. Raises ScraperError / PriceFetchError /
    CorrelationError on failure — callers should catch these and show a
    friendly message on the landing page instead.
    """
    headlines, _raw_path = scrape_ticker(ticker)
    scored_headlines = analyze_headlines(headlines)
    daily_sentiment = aggregate_daily_sentiment(scored_headlines)

    price_df, _price_path = get_price_data(ticker, start_date, end_date)
    db.resolve_pending_predictions(ticker, price_df)

    correlation = correlate_sentiment_with_price(daily_sentiment, price_df)
    prediction = predict_next_move(correlation["latest_compound"], correlation["correlation_coefficient"])

    merged = correlation["merged"]
    sentiment_price_chart = plot_sentiment_vs_price(merged)
    correlation_heatmap = plot_correlation_heatmap(merged)
    sentiment_distribution_chart = plot_sentiment_distribution(scored_headlines)

    ranked_headlines = sorted(scored_headlines, key=lambda h: h["compound_score"], reverse=True)
    top_bullish = ranked_headlines[:5]
    top_bearish = list(reversed(ranked_headlines[-5:]))

    return {
        "ticker": ticker,
        "start_date": start_date,
        "end_date": end_date,
        "headline_count": len(scored_headlines),
        "correlation_coefficient": correlation["correlation_coefficient"],
        "p_value": correlation["p_value"],
        "sample_size": correlation["sample_size"],
        "avg_sentiment_before_up": correlation["avg_sentiment_before_up"],
        "avg_sentiment_before_down": correlation["avg_sentiment_before_down"],
        "latest_compound": correlation["latest_compound"],
        "latest_date": correlation["latest_date"],
        "latest_close": correlation["latest_close"],
        "prediction": prediction,
        "sentiment_price_chart": sentiment_price_chart,
        "correlation_heatmap": correlation_heatmap,
        "sentiment_distribution_chart": sentiment_distribution_chart,
        "top_bullish": top_bullish,
        "top_bearish": top_bearish,
    }


@app.route("/", methods=["GET"])
def index():
    """Landing page with the ticker/date-range search form."""
    return render_template("index.html", example_tickers=EXAMPLE_TICKERS)


@app.route("/analyze", methods=["POST"])
def analyze():
    """Run the full pipeline for the submitted ticker/date range and show results."""
    ticker = request.form.get("ticker", "").strip().upper()
    start_date = request.form.get("start_date", "").strip()
    end_date = request.form.get("end_date", "").strip()

    if not ticker:
        return render_template(
            "index.html", example_tickers=EXAMPLE_TICKERS, error="Please enter a stock ticker."
        )
    if not start_date or not end_date:
        return render_template(
            "index.html", example_tickers=EXAMPLE_TICKERS, error="Please choose a start and end date."
        )
    if start_date >= end_date:
        return render_template(
            "index.html", example_tickers=EXAMPLE_TICKERS,
            error="The start date must be before the end date.",
        )

    try:
        context = _run_pipeline(ticker, start_date, end_date)
    except (ScraperError, PriceFetchError, CorrelationError) as exc:
        return render_template("index.html", example_tickers=EXAMPLE_TICKERS, error=str(exc))

    db.save_analysis(
        ticker=context["ticker"],
        start_date=context["start_date"],
        end_date=context["end_date"],
        headline_count=context["headline_count"],
        correlation_coefficient=context["correlation_coefficient"],
        p_value=context["p_value"],
        latest_compound=context["latest_compound"],
        prediction=context["prediction"],
        latest_date=context["latest_date"],
        latest_close=context["latest_close"],
    )

    return render_template("results.html", **context)


@app.route("/history", methods=["GET"])
def history():
    """List every past analysis, most recent first."""
    analyses = db.list_analyses()
    accuracy = db.get_accuracy_stats()
    return render_template("history.html", analyses=analyses, accuracy=accuracy)


@app.route("/accuracy", methods=["GET"])
def accuracy():
    """Show how often past predictions matched the actual next-day price move."""
    accuracy = db.get_accuracy_stats()
    return render_template("accuracy.html", accuracy=accuracy)


if __name__ == "__main__":
    app.run(debug=True, port=5001)
