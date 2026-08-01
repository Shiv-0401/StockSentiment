"""
visualizer.py

Renders the three charts shown on the results page:
  - Sentiment score over time, overlaid with closing price (dual y-axis)
  - A correlation heatmap across sentiment + price metrics
  - A histogram of the per-headline compound sentiment distribution

Uses matplotlib's non-interactive "Agg" backend (no display needed —
this runs inside a Flask request handler) and returns each chart as a
base64-encoded PNG data URI, so templates can embed them directly with
`<img src="{{ chart }}">` without writing chart files to static/.

All charts share a small dark color palette matching the app's Bootstrap
dark theme (see app/static/css/style.css) so they sit visually flush
with the rest of the page instead of looking like a pasted-in white chart.
"""

import base64
import io

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

# Palette matching the app's dark Bootstrap theme.
BG_COLOR = "#161923"
GRID_COLOR = "#2a2e3d"
TEXT_COLOR = "#e6e6f0"
ACCENT_PURPLE = "#7c5cff"
ACCENT_GREEN = "#3ddc84"
ACCENT_RED = "#ff6b6b"
ACCENT_AMBER = "#ffc857"

CORRELATION_COLUMNS = [
    "avg_compound", "avg_positive", "avg_negative", "avg_neutral",
    "Close", "pct_change", "next_day_return",
]
CORRELATION_LABELS = [
    "Sentiment", "Positive", "Negative", "Neutral",
    "Close", "Day Return", "Next-Day Return",
]


def _new_figure(figsize=(9, 4.5)):
    fig, ax = plt.subplots(figsize=figsize, dpi=110)
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.tick_params(colors=TEXT_COLOR, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    ax.grid(True, color=GRID_COLOR, linewidth=0.6, alpha=0.6)
    return fig, ax


def _fig_to_base64(fig):
    """Render a matplotlib Figure to a base64 PNG data URI and close it
    (matplotlib figures aren't garbage-collected automatically)."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    encoded = base64.b64encode(buffer.read()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def plot_sentiment_vs_price(merged_df):
    """Dual-axis line chart: daily average sentiment (left axis) against
    closing price (right axis), both over the same date range."""
    df = merged_df.sort_values("Date")
    dates = df["Date"]

    fig, ax_sentiment = _new_figure()
    ax_price = ax_sentiment.twinx()
    ax_price.set_facecolor("none")
    ax_price.tick_params(colors=TEXT_COLOR, labelsize=9)
    for spine in ax_price.spines.values():
        spine.set_color(GRID_COLOR)

    ax_sentiment.axhline(0, color=GRID_COLOR, linewidth=1)
    ax_sentiment.plot(
        dates, df["avg_compound"], color=ACCENT_PURPLE, marker="o",
        markersize=4, linewidth=2, label="Avg. Sentiment",
    )
    ax_price.plot(
        dates, df["Close"], color=ACCENT_GREEN, marker="o",
        markersize=4, linewidth=2, label="Close Price",
    )

    ax_sentiment.set_ylabel("Avg. Compound Sentiment", color=ACCENT_PURPLE)
    ax_price.set_ylabel("Close Price ($)", color=ACCENT_GREEN)
    ax_sentiment.set_title("Sentiment vs. Price Over Time", color=TEXT_COLOR, fontsize=12, pad=12)
    ax_sentiment.tick_params(axis="x", rotation=45)

    lines_1, labels_1 = ax_sentiment.get_legend_handles_labels()
    lines_2, labels_2 = ax_price.get_legend_handles_labels()
    legend = ax_sentiment.legend(
        lines_1 + lines_2, labels_1 + labels_2,
        loc="upper left", facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=9,
    )
    for text in legend.get_texts():
        text.set_color(TEXT_COLOR)

    return _fig_to_base64(fig)


def plot_correlation_heatmap(merged_df):
    """Correlation matrix heatmap across sentiment and price columns."""
    available = [c for c in CORRELATION_COLUMNS if c in merged_df.columns]
    labels = [CORRELATION_LABELS[CORRELATION_COLUMNS.index(c)] for c in available]

    corr = merged_df[available].corr().to_numpy()

    fig, ax = _new_figure(figsize=(6.5, 5.5))
    ax.grid(False)

    image = ax.imshow(corr, cmap="RdYlGn", vmin=-1, vmax=1)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", color=TEXT_COLOR, fontsize=8)
    ax.set_yticklabels(labels, color=TEXT_COLOR, fontsize=8)

    for i in range(len(labels)):
        for j in range(len(labels)):
            value = corr[i, j]
            text_color = "#101010" if abs(value) > 0.6 else TEXT_COLOR
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=text_color, fontsize=7)

    ax.set_title("Sentiment / Price Correlation Matrix", color=TEXT_COLOR, fontsize=12, pad=12)

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.ax.yaxis.set_tick_params(color=TEXT_COLOR, labelsize=8)
    plt.setp(colorbar.ax.get_yticklabels(), color=TEXT_COLOR)

    return _fig_to_base64(fig)


def plot_sentiment_distribution(scored_headlines):
    """Histogram of the per-headline compound sentiment scores."""
    scores = [h["compound_score"] for h in scored_headlines]

    fig, ax = _new_figure(figsize=(7, 4))

    bins = np.linspace(-1, 1, 21)
    counts, edges, patches = ax.hist(scores, bins=bins, edgecolor=BG_COLOR)

    for count, left_edge, patch in zip(counts, edges[:-1], patches):
        midpoint = left_edge + (edges[1] - edges[0]) / 2
        if midpoint < -0.05:
            patch.set_facecolor(ACCENT_RED)
        elif midpoint > 0.05:
            patch.set_facecolor(ACCENT_GREEN)
        else:
            patch.set_facecolor(ACCENT_AMBER)

    ax.axvline(0, color=TEXT_COLOR, linewidth=1, linestyle="--", alpha=0.6)
    ax.set_xlabel("Compound Sentiment Score", color=TEXT_COLOR)
    ax.set_ylabel("Headline Count", color=TEXT_COLOR)
    ax.set_title("Headline Sentiment Distribution", color=TEXT_COLOR, fontsize=12, pad=12)

    return _fig_to_base64(fig)
