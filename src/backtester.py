"""
backtester.py

Backtests the trained model (models/stock_predictor.pkl) against the
same held-out temporal test set it was evaluated on (model.py's
temporal_train_test_split — the most recent 20% of trading days).
Never re-touches the training data.

Produces, for the combined test set or a single ticker:
  - prediction accuracy by month
  - cumulative correct-prediction count/accuracy over time
  - a confusion matrix
  - a simple trading simulation: go long for a day when the model
    predicted UP, short when it predicted DOWN, and compound the actual
    next-day return.

Run directly for a printed summary (combined + per-ticker):
    python3 src/backtester.py
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.model import load_feature_matrix, load_model_bundle, temporal_train_test_split
from src.visualizer import ACCENT_GREEN, ACCENT_PURPLE, ACCENT_RED, TEXT_COLOR, _fig_to_base64, _new_figure

STARTING_CAPITAL = 10_000.0


def _add_actual_next_return(df):
    """Adds `actual_next_return` = next trading day's return, computed
    per-ticker so it never crosses tickers. The last row per ticker has
    no "next" day yet and gets NaN (dropped before the trading sim)."""
    df = df.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    next_close = df.groupby("Ticker")["Close"].shift(-1)
    df["actual_next_return"] = (next_close - df["Close"]) / df["Close"]
    return df


def load_backtest_frame(ticker=None):
    """
    Reconstructs the test set with model predictions attached:
    Date, Ticker, Close, target, predicted, probability_up, actual_next_return.
    """
    bundle = load_model_bundle()
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    full_df = load_feature_matrix()
    full_df = _add_actual_next_return(full_df)

    _train_df, test_df = temporal_train_test_split(full_df)
    if ticker:
        test_df = test_df[test_df["Ticker"] == ticker.upper()].reset_index(drop=True)

    if test_df.empty:
        return test_df

    probabilities = model.predict_proba(test_df[feature_columns])[:, 1]
    test_df = test_df.copy()
    test_df["probability_up"] = probabilities
    test_df["predicted"] = (probabilities >= 0.5).astype(int)
    test_df["correct"] = (test_df["predicted"] == test_df["target"]).astype(int)

    return test_df.sort_values("Date").reset_index(drop=True)


def monthly_accuracy(df):
    """Prediction accuracy grouped by calendar month (YYYY-MM)."""
    if df.empty:
        return []
    working = df.copy()
    working["month"] = working["Date"].str[:7]
    grouped = working.groupby("month")["correct"].agg(["sum", "count"]).reset_index()
    grouped["accuracy_pct"] = round(100 * grouped["sum"] / grouped["count"], 1)
    return [
        {"month": row["month"], "correct": int(row["sum"]), "total": int(row["count"]),
         "accuracy_pct": float(row["accuracy_pct"])}
        for _, row in grouped.iterrows()
    ]


def cumulative_accuracy(df):
    """Running total of correct predictions and running accuracy, in date order."""
    if df.empty:
        return []
    working = df.sort_values("Date").reset_index(drop=True)
    cumulative_correct = working["correct"].cumsum()
    cumulative_total = pd.Series(range(1, len(working) + 1))
    cumulative_pct = round(100 * cumulative_correct / cumulative_total, 2)
    return [
        {"date": date, "cumulative_correct": int(correct), "cumulative_accuracy_pct": float(pct)}
        for date, correct, pct in zip(working["Date"], cumulative_correct, cumulative_pct)
    ]


def confusion_matrix(df):
    """Confusion matrix for the "up" class as positive."""
    if df.empty:
        return {"true_positive": 0, "false_positive": 0, "true_negative": 0, "false_negative": 0}
    tp = int(((df["predicted"] == 1) & (df["target"] == 1)).sum())
    fp = int(((df["predicted"] == 1) & (df["target"] == 0)).sum())
    tn = int(((df["predicted"] == 0) & (df["target"] == 0)).sum())
    fn = int(((df["predicted"] == 0) & (df["target"] == 1)).sum())
    return {"true_positive": tp, "false_positive": fp, "true_negative": tn, "false_negative": fn}


def trading_simulation(df, starting_capital=STARTING_CAPITAL):
    """
    Simple long/short simulation: go long for a day when the model
    predicted UP, short when it predicted DOWN, and compound the actual
    next-day return onto the running capital. Rows with no next-day
    return yet (the most recent day in the set) are excluded.
    """
    tradable = df.dropna(subset=["actual_next_return"]).sort_values("Date").reset_index(drop=True)
    if tradable.empty:
        return {
            "starting_capital": starting_capital,
            "ending_capital": starting_capital,
            "total_return_pct": 0.0,
            "trades": 0,
            "equity_curve": [],
        }

    capital = starting_capital
    equity_curve = []
    for _, row in tradable.iterrows():
        position = 1 if row["predicted"] == 1 else -1
        capital *= (1 + position * row["actual_next_return"])
        equity_curve.append({"date": row["Date"], "ticker": row["Ticker"], "capital": round(capital, 2)})

    return {
        "starting_capital": starting_capital,
        "ending_capital": round(capital, 2),
        "total_return_pct": round(100 * (capital / starting_capital - 1), 2),
        "trades": len(tradable),
        "equity_curve": equity_curve,
    }


def plot_cumulative_accuracy(cumulative_rows):
    """Line chart of running prediction accuracy over the test set."""
    fig, ax = _new_figure(figsize=(8, 4))
    dates = [row["date"] for row in cumulative_rows]
    accuracy = [row["cumulative_accuracy_pct"] for row in cumulative_rows]

    ax.axhline(50, color="#5a5f73", linewidth=1, linestyle="--")
    ax.plot(dates, accuracy, color=ACCENT_PURPLE, linewidth=2)
    ax.set_ylabel("Cumulative Accuracy (%)", color=TEXT_COLOR)
    ax.set_title("Backtest: Cumulative Prediction Accuracy", color=TEXT_COLOR, fontsize=12, pad=12)
    ax.set_xticks(dates[:: max(1, len(dates) // 8)])
    ax.tick_params(axis="x", rotation=45)
    return _fig_to_base64(fig)


def plot_equity_curve(equity_curve, starting_capital=STARTING_CAPITAL):
    """Line chart of the trading simulation's equity curve."""
    fig, ax = _new_figure(figsize=(8, 4))
    dates = [row["date"] for row in equity_curve]
    capital = [row["capital"] for row in equity_curve]
    color = ACCENT_GREEN if (capital and capital[-1] >= starting_capital) else ACCENT_RED

    ax.axhline(starting_capital, color="#5a5f73", linewidth=1, linestyle="--")
    ax.plot(dates, capital, color=color, linewidth=2)
    ax.set_ylabel("Simulated Capital ($)", color=TEXT_COLOR)
    ax.set_title("Backtest: Long/Short Trading Simulation", color=TEXT_COLOR, fontsize=12, pad=12)
    ax.set_xticks(dates[:: max(1, len(dates) // 8)])
    ax.tick_params(axis="x", rotation=45)
    return _fig_to_base64(fig)


def run_backtest(ticker=None, with_charts=False):
    """Full backtest report for `ticker` (or the combined test set if None)."""
    df = load_backtest_frame(ticker)
    if df.empty:
        return None

    monthly = monthly_accuracy(df)
    cumulative = cumulative_accuracy(df)
    matrix = confusion_matrix(df)
    trading = trading_simulation(df)

    overall_correct = int(df["correct"].sum())
    overall_total = len(df)

    report = {
        "ticker": ticker.upper() if ticker else "ALL",
        "overall_accuracy_pct": round(100 * overall_correct / overall_total, 1) if overall_total else None,
        "overall_correct": overall_correct,
        "overall_total": overall_total,
        "monthly_accuracy": monthly,
        "cumulative_accuracy": cumulative,
        "confusion_matrix": matrix,
        "trading_simulation": trading,
    }

    if with_charts and cumulative and trading["equity_curve"]:
        report["cumulative_accuracy_chart"] = plot_cumulative_accuracy(cumulative)
        report["equity_curve_chart"] = plot_equity_curve(trading["equity_curve"])

    return report


def _print_report(report):
    print(f"\n=== Backtest: {report['ticker']} ===")
    print(f"Overall accuracy: {report['overall_accuracy_pct']}% "
          f"({report['overall_correct']}/{report['overall_total']})")
    print("Confusion matrix:", report["confusion_matrix"])
    sim = report["trading_simulation"]
    print(f"Trading sim: ${sim['starting_capital']:,.2f} -> ${sim['ending_capital']:,.2f} "
          f"({sim['total_return_pct']:+.2f}%) over {sim['trades']} trades")
    print("Monthly accuracy:")
    for row in report["monthly_accuracy"]:
        print(f"  {row['month']}: {row['accuracy_pct']}% ({row['correct']}/{row['total']})")


def main():
    combined = run_backtest(ticker=None)
    if combined:
        _print_report(combined)

    full_df = load_feature_matrix()
    for ticker in sorted(full_df["Ticker"].unique()):
        report = run_backtest(ticker=ticker)
        if report:
            _print_report(report)


if __name__ == "__main__":
    main()
