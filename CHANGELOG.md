# Changelog

All notable changes to StockSentiment are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Docstrings for all functions in `src/sentiment.py`, covering purpose,
  parameters, and return values.

## [1.0.0] - 2026-08-02

### Added
- Headline scraper (`src/scraper.py`) pulling recent financial news from
  Yahoo Finance's RSS feed and saving results as timestamped JSON.
- Sentiment scoring (`src/sentiment.py`) using VADER and TextBlob, with
  per-headline and daily-aggregate scores.
- Historical price fetcher (`src/prices.py`) via `yfinance`, saved as CSV.
- Sentiment/price correlator (`src/correlator.py`) computing next-day
  return correlation and a bullish/bearish/neutral signal.
- Chart rendering (`src/visualizer.py`) producing base64-encoded
  matplotlib PNGs for sentiment vs. price, correlation heatmap, and
  sentiment distribution.
- SQLite persistence (`src/db.py`) for analysis run history.
- Flask web app (`app/app.py`) with `/`, `/analyze`, and `/history` routes
  and a Bootstrap 5 dark-theme UI.
