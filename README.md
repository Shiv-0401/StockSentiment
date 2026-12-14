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

StockSentiment has two parts: a **sentiment analysis** you run on demand
for one ticker, and an **XGBoost model** trained offline on price,
technical and sentiment features, with SHAP explanations and a backtest.

### Sentiment analysis (`/analyze`)

1. **Scrape.** `src/scraper.py` fetches up to 50 recent headlines for
   the ticker from Finviz's quote page (`requests` + BeautifulSoup). If
   Finviz can't be reached or its news table doesn't parse, it falls
   back to NewsAPI, which needs a `NEWS_API_KEY` in `.env` (see
   `.env.example`). Each scrape is saved as timestamped JSON under
   `data/raw/`.

2. **Score sentiment.** `src/sentiment.py` runs each headline through
   two analyzers:
   - **VADER** (`nltk.sentiment.vader`), a lexicon/rule-based model tuned
     for short, informal text, which outputs positive / negative /
     neutral proportions plus a normalized compound score.
   - **TextBlob**, a general-purpose analyzer, contributing a polarity
     score and a subjectivity score.

   Each headline's `compound_score` is the average of VADER's compound
   score and TextBlob's polarity. Headlines are then grouped by
   publish date and averaged into one sentiment score per day.

3. **Fetch prices.** `src/prices.py` pulls daily OHLCV data for the
   same ticker and date range via `yfinance`, and saves it as CSV under
   `data/cleaned/`.

4. **Correlate.** `src/correlator.py` joins daily sentiment with price
   data by date, computes each day's *next-day* return, and calculates
   the Pearson correlation between same-day sentiment and next-day
   return. The coefficient is only reported when there are at least 3
   overlapping days and sentiment isn't constant. It also reports the
   average sentiment on days before a price increase and before a
   decrease.

5. **Signal.** The latest daily sentiment becomes a rule-based signal.
   It is *neutral* if there is no correlation or if the absolute
   sentiment is below 0.05. Otherwise the direction is the sentiment's
   sign, flipped when the correlation is negative. Confidence comes from
   the size of the correlation: *high* at |r| ≥ 0.5, *medium* at
   |r| ≥ 0.2, otherwise *low*.

6. **Visualize.** `src/visualizer.py` renders three matplotlib charts
   (sentiment vs. price over time, a correlation heatmap, and a
   sentiment distribution histogram) as base64 PNGs, so the Flask app
   can embed them directly without writing chart files to disk.

7. **Track accuracy.** Every run is saved to a local SQLite database
   (`data/stocksentiment.db`) and listed on the History page. When you
   later analyze the same ticker, `src/db.py` grades any earlier
   prediction against the first trading day after it: did the close go
   up, down or stay flat? The Accuracy page counts only *up* and *down*
   calls. Neutral signals are left out, and a flat day counts as a miss.

### XGBoost model (`/predict/<ticker>`)

1. **Features.** `src/feature_builder.py` builds a feature matrix from
   two years of daily prices for a list of tickers (by default AAPL,
   TSLA, GOOGL, MSFT, AMZN and NVDA), with 13 features per day:
   - **Sentiment:** daily average sentiment, its 3-day rolling average,
     and its day-over-day change.
   - **Price/technical:** 5/10/20-day moving averages, daily return,
     14-day RSI (Wilder's), volume change %, and 10-day price momentum.
   - **Lag:** the previous day's return, and the 3-day and 5-day
     returns as of the previous close.

   The target is 1 if the next trading day closes higher than today,
   otherwise 0. The scraper only returns *current* headlines, so most
   historical days have no sentiment; those days are filled with 0
   (neutral) rather than dropped. Rows without a full feature window or
   a next-day close are dropped. The matrix is saved to
   `data/cleaned/feature_matrix.csv`.

2. **Training.** `src/model.py` trains an `XGBClassifier` (200 trees,
   max depth 4, learning rate 0.05, 0.8 row and column subsampling). The
   train/test split is by date and never shuffled: the oldest 80% of
   trading days train the model, the most recent 20% test it, and every
   ticker's row for a given date lands on the same side. The script
   reports AUC-ROC, accuracy, precision, recall and F1 on the test set,
   and saves the model, feature list and test metrics to
   `models/stock_predictor.pkl`.

3. **Prediction.** For `/predict/<ticker>`, the app builds today's
   feature row from the last 90 calendar days of prices plus a fresh headline
   scrape, and scores it. The call is *up* if P(up) ≥ 0.5, otherwise
   *down*. Confidence depends on how far P(up) is from 0.5: *high* at
   0.15 or more, *medium* at 0.07 or more, otherwise *low*.

4. **SHAP explanations.** `shap.TreeExplainer` computes each feature's
   contribution to that single prediction. The page shows the eight
   features with the largest absolute SHAP values, pushing toward *up*
   or *down*. When training, `src/model.py` also saves a global ranking
   by mean |SHAP| over the test set.

5. **Backtest.** `src/backtester.py` re-scores the same held-out test
   set (it never touches the training rows) for one ticker, or for all
   tickers combined if the ticker has no test rows. It reports overall
   and monthly accuracy, cumulative accuracy over time, and a confusion
   matrix with *up* as the positive class. It also runs a simple
   long/short simulation: starting from $10,000, it goes long for a day
   when the model predicted up and short when it predicted down,
   compounding the actual next-day return. The simulation ignores
   trading costs and slippage.

To rebuild the feature matrix and retrain:

```bash
python3 src/feature_builder.py [TICKER ...]
python3 src/model.py
python3 src/backtester.py      # optional: prints combined and per-ticker backtests
```

### A note on the predictions

A handful of headlines a day is a small sample, and correlation between
sentiment and short-term price moves is often weak or noisy in
practice. The bullish/bearish signal on the results page is a
transparent, rule-based read on the data you just pulled. The model's
backtest uses one held-out period and a frictionless simulation, so its
numbers are not evidence of a working trading strategy. Treat both as
conversation starters, not investment guidance.

## Project Structure

```
StockSentiment/
├── data/
│   ├── raw/          # scraped headlines, as JSON (one file per scrape run)
│   └── cleaned/       # historical price data, as CSV
├── src/
│   ├── scraper.py      # Finviz headline scraper (NewsAPI fallback)
│   ├── sentiment.py     # VADER + TextBlob scoring, daily aggregation
│   ├── prices.py        # yfinance historical price fetcher
│   ├── correlator.py    # sentiment/price correlation + prediction
│   ├── visualizer.py    # matplotlib charts (base64-encoded PNGs)
│   ├── feature_builder.py # model feature matrix (sentiment + technical + lag)
│   ├── model.py          # XGBoost training, evaluation, SHAP explanations
│   ├── backtester.py     # held-out backtest + long/short simulation
│   └── db.py             # SQLite persistence for analysis history
├── app/
│   ├── app.py             # Flask routes (/, /analyze, /history, /accuracy, /predict/<ticker>)
│   ├── templates/         # Jinja templates (newsprint theme)
│   └── static/             # CSS + JS
├── models/                  # trained model bundle (stock_predictor.pkl)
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

- Finviz (and the NewsAPI fallback) only return *recent* headlines
  (not historical ones), so sentiment coverage is strongest for the last
  few days regardless of how far back the price date range goes.
- Correlation requires overlapping sentiment + price dates with at
  least 3 data points and non-constant sentiment; otherwise the
  correlation coefficient is reported as "n/a" rather than a
  misleading number computed from too little data.
- This tool does not account for after-hours news, other tickers'
  headlines mentioning this company, or macro market conditions — all
  of which move stock prices far more than the sentiment of a handful
  of headlines.
