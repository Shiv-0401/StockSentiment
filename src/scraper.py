"""
scraper.py

Pulls recent financial news headlines for a given stock ticker and saves
them as timestamped raw JSON files under data/raw/. Downstream modules
(sentiment.py, correlator.py) read that JSON back in rather than
re-scraping, so a single scrape can be reused for multiple analyses.

Two sources, tried in order:
  1. Finviz (https://finviz.com/quote.ashx?t=TICKER) — scraped directly
     with requests + BeautifulSoup. No API key needed and, unlike
     Yahoo Finance's old RSS feed, not aggressively rate-limited.
  2. NewsAPI (https://newsapi.org/v2/everything) — used as a fallback
     if Finviz can't be reached or its page layout doesn't parse.
     Requires a free-tier API key in the NEWS_API_KEY environment
     variable (see .env.example).

Both sources are normalized to the same output shape, so nothing
downstream needs to know or care which one actually served the data:
    {"ticker", "title", "link", "published", "fetched_at"}
"""

import json
import os
import sys
from datetime import datetime, timezone

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv()

RAW_DATA_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "data", "raw")
)

FINVIZ_URL_TEMPLATE = "https://finviz.com/quote.ashx?t={ticker}"
NEWSAPI_URL = "https://newsapi.org/v2/everything"
NEWS_API_KEY_ENV_VAR = "NEWS_API_KEY"

REQUEST_HEADERS = {
    # Finviz blocks the default python-requests user-agent outright; a
    # browser-like one keeps both requests reliable.
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}

REQUEST_TIMEOUT_SECONDS = 10


class ScraperError(Exception):
    """Raised when headlines can't be fetched for a ticker from any source."""


# --- Finviz -------------------------------------------------------------

def _parse_finviz_timestamp(cell_text, current_date):
    """
    Finviz's news table only prints the date on the first headline of
    each day; later rows the same day show just a time (e.g. "08:30AM").
    Given the current row's raw cell text and the most recently seen
    date, returns (parsed_datetime, date_to_carry_into_the_next_row).
    """
    text = cell_text.strip()
    parts = text.split(" ", 1)

    if len(parts) == 2:
        date_part, time_part = parts
        current_date = datetime.strptime(date_part, "%b-%d-%y").date()
    else:
        time_part = parts[0]

    if current_date is None:
        # Malformed first row — fall back to today rather than failing
        # the whole scrape over one bad timestamp.
        current_date = datetime.now(timezone.utc).date()

    time_obj = datetime.strptime(time_part, "%I:%M%p").time()
    return datetime.combine(current_date, time_obj), current_date


def _fetch_finviz_headlines(ticker, limit):
    """Scrape the news table from Finviz's quote page for `ticker`."""
    url = FINVIZ_URL_TEMPLATE.format(ticker=ticker)

    try:
        response = requests.get(url, headers=REQUEST_HEADERS, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise ScraperError(f"Finviz request failed: {exc}") from exc

    soup = BeautifulSoup(response.text, "lxml")
    news_table = soup.find(id="news-table")
    if news_table is None:
        raise ScraperError("Finviz news table not found (page layout may have changed, or the ticker is invalid).")

    fetched_at = datetime.now(timezone.utc).isoformat()
    headlines = []
    current_date = None

    for row in news_table.find_all("tr"):
        cells = row.find_all("td")
        if len(cells) < 2:
            continue

        link_tag = cells[1].find("a")
        if link_tag is None:
            continue
        title = link_tag.get_text(strip=True)
        if not title:
            continue

        try:
            published, current_date = _parse_finviz_timestamp(cells[0].get_text(), current_date)
        except ValueError:
            # One unparsable timestamp shouldn't sink the whole scrape —
            # skip that row and keep going.
            continue

        headlines.append({
            "ticker": ticker,
            "title": title,
            "link": link_tag.get("href", ""),
            "published": published.isoformat(),
            "fetched_at": fetched_at,
        })

        if len(headlines) >= limit:
            break

    return headlines


# --- NewsAPI (fallback) --------------------------------------------------

def _fetch_newsapi_headlines(ticker, limit):
    """Fetch recent articles mentioning `ticker` from NewsAPI's /everything endpoint."""
    api_key = os.environ.get(NEWS_API_KEY_ENV_VAR)
    if not api_key:
        raise ScraperError(
            f"{NEWS_API_KEY_ENV_VAR} is not set — add it to your .env file "
            "(see .env.example) to enable the NewsAPI fallback."
        )

    params = {
        "q": ticker,
        "apiKey": api_key,
        "sortBy": "publishedAt",
        "language": "en",
        "pageSize": min(limit, 100),
    }

    try:
        response = requests.get(
            NEWSAPI_URL, params=params, headers=REQUEST_HEADERS, timeout=REQUEST_TIMEOUT_SECONDS
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise ScraperError(f"NewsAPI request failed: {exc}") from exc
    except ValueError as exc:
        raise ScraperError(f"NewsAPI returned an unparsable response: {exc}") from exc

    if payload.get("status") != "ok":
        raise ScraperError(f"NewsAPI error: {payload.get('message', 'unknown error')}")

    fetched_at = datetime.now(timezone.utc).isoformat()
    headlines = []
    for article in payload.get("articles", [])[:limit]:
        title = (article.get("title") or "").strip()
        if not title:
            continue
        headlines.append({
            "ticker": ticker,
            "title": title,
            "link": article.get("url", ""),
            "published": article.get("publishedAt") or fetched_at,
            "fetched_at": fetched_at,
        })

    return headlines


# --- Public entry points --------------------------------------------------

def fetch_headlines(ticker, limit=50):
    """
    Fetch up to `limit` recent headlines for `ticker`, trying Finviz
    first and falling back to NewsAPI if Finviz fails or returns
    nothing. Returns a list of dicts:
        {"ticker", "title", "link", "published", "fetched_at"}
    Raises ScraperError only if both sources fail.
    """
    ticker = (ticker or "").strip().upper()
    if not ticker:
        raise ScraperError("A ticker symbol is required.")

    print(f"[scraper] SOURCE CHECK: trying Finviz for {ticker}...", file=sys.stderr)
    finviz_error = None
    try:
        headlines = _fetch_finviz_headlines(ticker, limit)
        if headlines:
            print(f"[scraper] SOURCE USED: Finviz for {ticker} ({len(headlines)} headlines).", file=sys.stderr)
            return headlines
        finviz_error = "no headlines in the news table"
    except ScraperError as exc:
        finviz_error = str(exc)

    print(f"[scraper] Finviz failed for {ticker} ({finviz_error}); trying NewsAPI fallback.", file=sys.stderr)

    try:
        headlines = _fetch_newsapi_headlines(ticker, limit)
        print(f"[scraper] SOURCE USED: NewsAPI for {ticker} ({len(headlines)} headlines).", file=sys.stderr)
        return headlines
    except ScraperError as newsapi_exc:
        raise ScraperError(
            f"Could not fetch headlines for {ticker}. "
            f"Finviz: {finviz_error}. NewsAPI: {newsapi_exc}"
        ) from newsapi_exc


def save_headlines(ticker, headlines):
    """
    Save a list of headline dicts to data/raw/<TICKER>_<timestamp>.json.
    Returns the path written to.
    """
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    ticker = (ticker or "").strip().upper()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"{ticker}_{timestamp}.json"
    path = os.path.join(RAW_DATA_DIR, filename)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(headlines, f, indent=2)

    return path


def scrape_ticker(ticker, limit=50):
    """
    Convenience entry point: fetch headlines for `ticker` and save them
    to data/raw/. Returns (headlines, saved_path).
    """
    headlines = fetch_headlines(ticker, limit=limit)
    if not headlines:
        raise ScraperError(f"No headlines found for {ticker}.")
    saved_path = save_headlines(ticker, headlines)
    return headlines, saved_path


if __name__ == "__main__":
    symbol = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    found, saved_to = scrape_ticker(symbol)
    print(f"Fetched {len(found)} headlines for {symbol}, saved to {saved_to}")
