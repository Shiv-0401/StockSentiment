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

All charts share a newsprint style matching the app's "financial pages"
look (see app/static/css/style.css): paper background, black axes, serif
titles, and green/red for gains and losses.
"""

import base64
import io

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Patch

# Palette matching the CSS variables in app/static/css/style.css.
BG_COLOR = "#F4F1EA"       # newsprint
SURFACE_COLOR = "#FBF9F4"
TEXT_COLOR = "#1A1A1A"     # ink
MUTED_COLOR = "#5C5A55"
GRID_COLOR = "#CFC8B8"     # column rules
ACCENT_GREEN = "#0A7D43"   # gain
ACCENT_RED = "#B3261E"     # loss
NEUTRAL_COLOR = "#6B6B6B"

# Diverging map for correlations: loss red -> paper -> gain green.
NEWSPRINT_DIVERGING = LinearSegmentedColormap.from_list(
    "newsprint_diverging", [ACCENT_RED, SURFACE_COLOR, ACCENT_GREEN]
)

NEWSPRINT_STYLE = {
    "figure.facecolor": BG_COLOR,
    "axes.facecolor": BG_COLOR,
    "savefig.facecolor": BG_COLOR,
    "axes.edgecolor": TEXT_COLOR,
    "axes.linewidth": 0.8,
    "axes.labelcolor": TEXT_COLOR,
    "axes.titlecolor": TEXT_COLOR,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID_COLOR,
    "grid.linewidth": 0.6,
    "xtick.color": TEXT_COLOR,
    "ytick.color": TEXT_COLOR,
    "text.color": TEXT_COLOR,
    "font.family": "serif",
    "font.serif": ["Source Serif 4", "Georgia", "Times New Roman", "DejaVu Serif"],
    "legend.frameon": False,
}
plt.rcParams.update(NEWSPRINT_STYLE)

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
    ax.tick_params(labelsize=9)
    return fig, ax


def _relative_luminance(color):
    channels = [
        c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
        for c in to_rgb(color)
    ]
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def _readable_text_on(background):
    """Ink or paper, whichever contrasts more with `background`."""
    bg = _relative_luminance(background)
    ink, paper = _relative_luminance(TEXT_COLOR), _relative_luminance(SURFACE_COLOR)
    ink_ratio = (max(bg, ink) + 0.05) / (min(bg, ink) + 0.05)
    paper_ratio = (max(bg, paper) + 0.05) / (min(bg, paper) + 0.05)
    return TEXT_COLOR if ink_ratio >= paper_ratio else SURFACE_COLOR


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
    """Dual-axis chart: daily average sentiment as green/red bars (left
    axis) against closing price as a black line (right axis), both over
    the same date range."""
    df = merged_df.sort_values("Date")
    dates = df["Date"]

    fig, ax_sentiment = _new_figure()
    ax_price = ax_sentiment.twinx()
    ax_price.set_facecolor("none")
    ax_price.spines["right"].set_visible(True)
    ax_price.grid(False)
    ax_price.tick_params(labelsize=9)

    sentiment = df["avg_compound"]
    bar_colors = [
        ACCENT_GREEN if value > 0 else ACCENT_RED if value < 0 else NEUTRAL_COLOR
        for value in sentiment
    ]
    ax_sentiment.axhline(0, color=TEXT_COLOR, linewidth=0.8)
    ax_sentiment.bar(dates, sentiment, color=bar_colors, width=0.6)
    ax_price.plot(
        dates, df["Close"], color=TEXT_COLOR, marker="o",
        markersize=3.5, linewidth=1.6, label="Close Price",
    )

    ax_sentiment.set_ylabel("Avg. Compound Sentiment")
    ax_price.set_ylabel("Close Price ($)")
    ax_sentiment.set_title("Sentiment vs. Price Over Time", fontsize=13, pad=30)
    ax_sentiment.tick_params(axis="x", rotation=45)

    # Bars are colored per day, so the legend gets one swatch per tone.
    sentiment_handles = [
        Patch(color=ACCENT_GREEN, label="Positive sentiment"),
        Patch(color=ACCENT_RED, label="Negative sentiment"),
    ]
    price_handles, price_labels = ax_price.get_legend_handles_labels()
    ax_sentiment.legend(
        sentiment_handles + price_handles,
        [h.get_label() for h in sentiment_handles] + price_labels,
        loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=9,
        borderaxespad=0.2, handlelength=1.6, columnspacing=1.5,
    )

    return _fig_to_base64(fig)


def plot_correlation_heatmap(merged_df):
    """Correlation matrix heatmap across sentiment and price columns."""
    available = [c for c in CORRELATION_COLUMNS if c in merged_df.columns]
    labels = [CORRELATION_LABELS[CORRELATION_COLUMNS.index(c)] for c in available]

    corr = merged_df[available].corr().to_numpy()

    fig, ax = _new_figure(figsize=(6.5, 5.5))
    ax.grid(False)

    image = ax.imshow(corr, cmap=NEWSPRINT_DIVERGING, vmin=-1, vmax=1)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)

    for i in range(len(labels)):
        for j in range(len(labels)):
            value = corr[i, j]
            text_color = _readable_text_on(NEWSPRINT_DIVERGING((value + 1) / 2))
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=text_color, fontsize=7)

    for spine in ax.spines.values():
        spine.set_visible(True)
    ax.set_title("Sentiment / Price Correlation Matrix", fontsize=13, pad=12)

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.ax.yaxis.set_tick_params(labelsize=8)
    colorbar.outline.set_edgecolor(TEXT_COLOR)
    colorbar.outline.set_linewidth(0.8)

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
            patch.set_facecolor(NEUTRAL_COLOR)

    ax.axvline(0, color=TEXT_COLOR, linewidth=0.8, linestyle="--")
    ax.set_xlabel("Compound Sentiment Score, bearish to bullish")
    ax.set_ylabel("Headline Count")
    ax.set_title("Headline Sentiment Distribution", fontsize=13, pad=12)

    return _fig_to_base64(fig)
