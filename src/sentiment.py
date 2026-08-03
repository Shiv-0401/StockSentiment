"""
sentiment.py

Scores headline text with two independent sentiment engines:
  - VADER (nltk.sentiment.vader) — a lexicon/rule-based analyzer tuned
    for short, informal text like headlines and social media. It
    natively outputs positive/negative/neutral proportions plus a single
    normalized "compound" score in [-1, 1].
  - TextBlob — a general-purpose analyzer used here as a second opinion,
    contributing a polarity score ([-1, 1]) and a subjectivity score
    ([0, 1], how opinion-laden vs. factual the text reads).

Each headline's final `compound_score` blends VADER's compound score
with TextBlob's polarity (simple average) so a single number is
available for ranking/correlation, while the raw pos/neg/neu/polarity/
subjectivity values are kept too for anyone who wants the detail.
"""

from collections import defaultdict
from datetime import datetime

import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from textblob import TextBlob


def _ensure_vader_lexicon():
    """Download VADER's lexicon on first use if it isn't already present.

    Checks NLTK's local data directory for the VADER lexicon and fetches
    it quietly (no progress output) if it can't be found. Called once at
    import time so downstream calls to `analyze_headline` never hit a
    missing-lexicon error.

    Args:
        None.

    Returns:
        None. Has the side effect of downloading the lexicon to disk.
    """
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)


_ensure_vader_lexicon()

# Loaded once at import time so repeated calls don't re-read the lexicon
# from disk on every headline.
_vader = SentimentIntensityAnalyzer()


def analyze_headline(text):
    """
    Score a single piece of text with both VADER and TextBlob.

    Args:
        text (str): The headline (or any short text) to score. `None` or
            an empty string is treated as empty text rather than raising.

    Returns:
        {
            "vader_negative": float,   # 0..1
            "vader_neutral": float,    # 0..1
            "vader_positive": float,   # 0..1
            "vader_compound": float,   # -1..1
            "textblob_polarity": float,      # -1..1
            "textblob_subjectivity": float,  # 0..1
            "compound_score": float,   # -1..1, blended headline-level score
        }
    """
    text = text or ""

    vader_scores = _vader.polarity_scores(text)
    blob = TextBlob(text)

    compound_score = (vader_scores["compound"] + blob.sentiment.polarity) / 2

    return {
        "vader_negative": vader_scores["neg"],
        "vader_neutral": vader_scores["neu"],
        "vader_positive": vader_scores["pos"],
        "vader_compound": vader_scores["compound"],
        "textblob_polarity": blob.sentiment.polarity,
        "textblob_subjectivity": blob.sentiment.subjectivity,
        "compound_score": round(compound_score, 4),
    }


def analyze_headlines(headlines):
    """
    Score a list of headline dicts (as produced by scraper.fetch_headlines,
    each with at least a "title" key).

    Args:
        headlines (list[dict]): Headline records to score. Each dict must
            have at least a "title" key; any other keys (e.g. "published",
            "url") are preserved unchanged in the output.

    Returns:
        list[dict]: A new list of dicts — the original headline fields
        plus the sentiment fields from `analyze_headline()` merged in.
    """
    scored = []
    for headline in headlines:
        scores = analyze_headline(headline.get("title", ""))
        scored.append({**headline, **scores})
    return scored


def _date_only(iso_timestamp):
    """Extract just the YYYY-MM-DD date portion from an ISO-8601 timestamp.

    Tolerates a missing value (falls back to today's UTC date) or a
    malformed one (falls back to the first 10 characters of the string).

    Args:
        iso_timestamp (str): An ISO-8601 timestamp string, e.g.
            "2024-01-05T14:30:00". May be `None` or empty.

    Returns:
        str: The date portion in "YYYY-MM-DD" form.
    """
    if not iso_timestamp:
        return datetime.utcnow().date().isoformat()
    try:
        return datetime.fromisoformat(iso_timestamp).date().isoformat()
    except ValueError:
        return iso_timestamp[:10]


def aggregate_daily_sentiment(scored_headlines):
    """
    Group scored headlines by calendar date (based on their "published"
    timestamp) and average each sentiment dimension per day.

    Args:
        scored_headlines (list[dict]): Headlines already scored by
            `analyze_headline`/`analyze_headlines`, each expected to have
            "published", "compound_score", "vader_positive",
            "vader_negative", and "vader_neutral" keys.

    Returns:
        list[dict]: One entry per calendar date, sorted oldest-to-newest:
        {
            "date": "YYYY-MM-DD",
            "avg_compound": float,
            "avg_positive": float,
            "avg_negative": float,
            "avg_neutral": float,
            "headline_count": int,
        }
    """
    by_date = defaultdict(list)
    for headline in scored_headlines:
        date_key = _date_only(headline.get("published"))
        by_date[date_key].append(headline)

    daily = []
    for date_key, day_headlines in by_date.items():
        count = len(day_headlines)
        daily.append({
            "date": date_key,
            "avg_compound": round(sum(h["compound_score"] for h in day_headlines) / count, 4),
            "avg_positive": round(sum(h["vader_positive"] for h in day_headlines) / count, 4),
            "avg_negative": round(sum(h["vader_negative"] for h in day_headlines) / count, 4),
            "avg_neutral": round(sum(h["vader_neutral"] for h in day_headlines) / count, 4),
            "headline_count": count,
        })

    daily.sort(key=lambda row: row["date"])
    return daily
