# StockSentiment

StockSentiment scrapes recent financial news headlines for a stock ticker,
scores their sentiment with two independent NLP libraries, and checks how
closely that sentiment lines up with the stock's next-day price movement.
It's a small research/education tool for exploring the "does the news
move the stock" question — **it is not a trading system and its
predictions are not financial advice.**

## Design

The interface is set like the financial pages of a printed newspaper:
newsprint paper, a Playfair Display masthead over a thin double rule, a
ticker tape of recent sentiment readings, and headlines laid out as a
news column with their scores set in the margin. Numbers (tickers,
scores, prices) are in IBM Plex Mono, body text in Source Serif 4, and
color is kept for meaning only: green for bullish, red for bearish, ink
for everything else.

| Front page | Results |
| --- | --- |
| ![Front page](docs/screenshots/home.png) | ![Results page](docs/screenshots/results.png) |

| Model prediction | History |
| --- | --- |
| ![Prediction page](docs/screenshots/predict.png) | ![History page](docs/screenshots/history.png) |

| Accuracy | Phone (375px) |
| --- | --- |
| ![Accuracy page](docs/screenshots/accuracy.png) | ![Results page on a phone](docs/screenshots/results-mobile.png) |

## Methodology

1. **Scrape** — `src/scraper.py` fetches recent headlines for a ticker
   from Yahoo Finance's public RSS feed (`feedparser` + `requests`) and
   saves them as timestamped JSON under `data/raw/`.

2. **Score sentiment** — `src/sentiment.py` runs each headline through
   two analyzers:
   - **VADER** (`nltk.sentiment.vader`), a lexicon/rule-based model tuned
     for short, informal text, which natively outputs positive /
     negative / neutral proportions plus a normalized compound score.
   - **TextBlob**, a general-purpose analyzer, contributing a polarity
     score and a subjectivity score.

   Each headline's `compound_score` is the average of VADER's compound
   score and TextBlob's polarity. Headlines are then grouped by
   publish date and averaged into one sentiment score per day.

3. **Fetch prices** — `src/prices.py` pulls daily OHLCV data for the
   same ticker and date range via `yfinance`, and saves it as CSV under
   `data/cleaned/`.

4. **Correlate** — `src/correlator.py` joins daily sentiment with price
   data by date, computes each day's *next-day* return, and calculates
   the Pearson correlation coefficient between same-day sentiment and
   next-day return. It also reports the average sentiment on days that
   preceded a price increase vs. a decrease, and turns the most recent
   sentiment reading into a simple directional signal (bullish /
   bearish / neutral) using that correlation as context.

5. **Visualize** — `src/visualizer.py` renders three matplotlib charts
   (sentiment vs. price over time, a correlation heatmap, and a
   sentiment distribution histogram) as base64 PNGs, so the Flask app
   can embed them directly without writing chart files to disk.

Every analysis run's summary is saved to a local SQLite database
(`data/stocksentiment.db`) so it shows up on the History page.

### A note on the "prediction"

A handful of headlines a day is a small sample, and correlation between
sentiment and short-term price moves is often weak or noisy in
practice. The bullish/bearish signal shown on the results page is a
transparent, rule-based read on the data you just pulled — not a
validated trading strategy. Treat it as a conversation starter, not
investment guidance.

## Project Structure

```
StockSentiment/
├── data/
│   ├── raw/          # scraped headlines, as JSON (one file per scrape run)
│   └── cleaned/       # historical price data, as CSV
├── src/
│   ├── scraper.py      # Yahoo Finance RSS headline scraper
│   ├── sentiment.py     # VADER + TextBlob scoring, daily aggregation
│   ├── prices.py        # yfinance historical price fetcher
│   ├── correlator.py    # sentiment/price correlation + prediction
│   ├── visualizer.py    # matplotlib charts (base64-encoded PNGs)
│   └── db.py             # SQLite persistence for analysis history
├── app/
│   ├── app.py             # Flask routes (/, /analyze, /history)
│   ├── templates/         # Jinja templates (newsprint theme)
│   └── static/             # CSS + JS
├── notebooks/               # ad-hoc analysis / exploration
└── requirements.txt
```

## Setup

```bash
cd StockSentiment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The first run will download NLTK's VADER lexicon automatically
(`src/sentiment.py` handles this on import) — no manual `nltk.download()`
step is required, but it does need an internet connection the first time.

## Running

```bash
source venv/bin/activate
python app/app.py
```

Then open **http://127.0.0.1:5001** (a different port from other local
Flask projects on this machine, so both can run at once).

- Enter a ticker (or click one of the example chips) and a date range,
  then submit. The first request for a given ticker/range takes a few
  seconds — it's live-scraping headlines and pulling price history.
- Every completed analysis is saved automatically; view past runs on
  the **History** page.

## Limitations

- Yahoo Finance's RSS feed only returns *recent* headlines (not
  historical ones), so sentiment coverage is strongest for the last
  few days regardless of how far back the price date range goes.
- Correlation requires overlapping sentiment + price dates with at
  least 3 data points and non-constant sentiment; otherwise the
  correlation coefficient is reported as "n/a" rather than a
  misleading number computed from too little data.
- This tool does not account for after-hours news, other tickers'
  headlines mentioning this company, or macro market conditions — all
  of which move stock prices far more than the sentiment of a handful
  of headlines.
