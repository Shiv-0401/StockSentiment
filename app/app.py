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
from datetime import date

from flask import Flask, render_template, request

# Allow importing from the sibling src/ package regardless of the
# directory this app is launched from.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.scraper import scrape_ticker, ScraperError
from src.sentiment import analyze_headlines, aggregate_daily_sentiment
from src.prices import get_price_data, PriceFetchError
from src.correlator import correlate_sentiment_with_price, predict_next_move, CorrelationError
from src.visualizer import plot_sentiment_vs_price, plot_correlation_heatmap, plot_sentiment_distribution
from src.feature_builder import build_latest_features
from src.model import MODEL_PATH, explain_prediction, load_model_bundle
from src.backtester import run_backtest
from src import db

app = Flask(__name__)

db.init_db()

EXAMPLE_TICKERS = ["AAPL", "TSLA", "GOOGL", "MSFT", "AMZN", "NVDA"]

# Loaded lazily on first /predict request and cached — training doesn't
# happen at request time, so this is just deserializing a pickle.
_model_bundle = None


@app.context_processor
def inject_masthead_context():
    """Template-only values for the masthead and ticker tape in base.html:
    today's date, and the most recent sentiment score per ticker from
    past analyses (read-only)."""
    latest_by_ticker = {}
    for row in db.list_analyses():
        if row["ticker"] not in latest_by_ticker and row["latest_compound"] is not None:
            latest_by_ticker[row["ticker"]] = row["latest_compound"]
    tape_items = list(latest_by_ticker.items())[:12]
    return {"today": date.today(), "tape_items": tape_items}


class PredictionError(Exception):
    """Raised when /predict can't produce a prediction for a ticker."""


def _get_model_bundle():
    global _model_bundle
    if _model_bundle is None:
        if not os.path.exists(MODEL_PATH):
            raise PredictionError(
                "No trained model found. Run `python3 src/feature_builder.py` and then "
                "`python3 src/model.py` to build the feature matrix and train one."
            )
        _model_bundle = load_model_bundle()
    return _model_bundle


def _confidence_from_probability(probability):
    """High/Medium/Low confidence band based on how far the model's
    probability sits from a coin flip (0.5)."""
    strength = abs(probability - 0.5)
    if strength >= 0.15:
        return "High"
    elif strength >= 0.07:
        return "Medium"
    return "Low"


def _run_prediction(ticker):
    """
    Build today's feature row for `ticker`, score it with the trained
    model, and pull the SHAP explanation + this ticker's backtest
    accuracy. Returns the dict of template variables for predict.html.
    Raises PredictionError on any failure a user should see explained.
    """
    bundle = _get_model_bundle()
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    try:
        latest = build_latest_features(ticker)
    except PriceFetchError as exc:
        raise PredictionError(str(exc)) from exc

    if latest.empty:
        raise PredictionError(
            f"Not enough recent price history for {ticker} to compute all model features "
            "(needs ~20 trading days of history)."
        )

    feature_row = latest.iloc[[0]]
    probability_up = float(model.predict_proba(feature_row[feature_columns])[0][1])

    direction = "UP" if probability_up >= 0.5 else "DOWN"
    probability_pct = round((probability_up if direction == "UP" else 1 - probability_up) * 100, 1)
    confidence = _confidence_from_probability(probability_up)

    shap_explanation = explain_prediction(model, feature_row, feature_columns)
    shap_top = shap_explanation[:8]
    shap_max_abs = max((abs(item["shap_value"]) for item in shap_top), default=1) or 1

    backtest = run_backtest(ticker=ticker, with_charts=True)
    if backtest is None:
        backtest = run_backtest(ticker=None, with_charts=True)

    return {
        "ticker": ticker,
        "as_of_date": latest.iloc[0]["Date"],
        "as_of_close": round(float(latest.iloc[0]["Close"]), 2),
        "direction": direction,
        "probability_pct": probability_pct,
        "probability_up_pct": round(probability_up * 100, 1),
        "confidence": confidence,
        "shap_top": shap_top,
        "shap_max_abs": shap_max_abs,
        "backtest": backtest,
        "model_test_metrics": bundle["test_metrics"],
    }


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


@app.route("/predict/<ticker>", methods=["GET"])
def predict(ticker):
    """Run the trained XGBoost model on today's features for `ticker` and
    show the predicted direction, confidence, SHAP explanation, and this
    ticker's backtested accuracy."""
    ticker = (ticker or "").strip().upper()
    if not ticker:
        return render_template("index.html", example_tickers=EXAMPLE_TICKERS, error="Please enter a stock ticker.")

    try:
        context = _run_prediction(ticker)
    except PredictionError as exc:
        return render_template("index.html", example_tickers=EXAMPLE_TICKERS, error=str(exc))

    return render_template("predict.html", **context)


if __name__ == "__main__":
    app.run(debug=True, port=5001)
