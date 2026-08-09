"""
model.py

Trains an XGBoost classifier on data/cleaned/feature_matrix.csv (built by
feature_builder.py) to predict whether a stock closes up or down the
next trading day.

The train/test split is strictly temporal and never shuffled: the split
is made on the sorted list of unique dates (not row order), so every
ticker's row for a given date lands on the same side of the split. The
model trains on the oldest 80% of dates and is evaluated on the most
recent 20% — it never sees the future during training.

Run directly to train and save models/stock_predictor.pkl:
    python3 src/model.py
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.feature_builder import FEATURE_COLUMNS, FEATURE_MATRIX_PATH

MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
MODEL_PATH = os.path.join(MODELS_DIR, "stock_predictor.pkl")

TEST_FRACTION = 0.2


def load_feature_matrix(path=FEATURE_MATRIX_PATH):
    df = pd.read_csv(path)
    return df.sort_values(["Date", "Ticker"]).reset_index(drop=True)


def temporal_train_test_split(df, test_fraction=TEST_FRACTION):
    """
    Split `df` into train/test by date, never by shuffled row order: the
    oldest `1 - test_fraction` of unique trading days form the training
    set, the most recent `test_fraction` form the test set. Every row for
    a given date stays on the same side of the split.
    """
    unique_dates = sorted(df["Date"].unique())
    split_idx = int(len(unique_dates) * (1 - test_fraction))
    split_idx = max(1, min(split_idx, len(unique_dates) - 1))

    train_dates = set(unique_dates[:split_idx])
    test_dates = set(unique_dates[split_idx:])

    train_df = df[df["Date"].isin(train_dates)].reset_index(drop=True)
    test_df = df[df["Date"].isin(test_dates)].reset_index(drop=True)
    return train_df, test_df


def train_model(train_df, feature_columns=FEATURE_COLUMNS):
    X_train = train_df[feature_columns]
    y_train = train_df["target"]

    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, test_df, feature_columns=FEATURE_COLUMNS):
    X_test = test_df[feature_columns]
    y_test = test_df["target"]

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "auc_roc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "test_size": int(len(test_df)),
    }


def compute_shap_importance(model, df, feature_columns=FEATURE_COLUMNS):
    """Mean |SHAP value| per feature across `df`, sorted descending —
    a global feature-importance ranking, not tied to any one prediction."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(df[feature_columns])
    mean_abs = np.abs(shap_values).mean(axis=0)
    importance = sorted(
        zip(feature_columns, mean_abs.tolist()), key=lambda pair: pair[1], reverse=True
    )
    return [{"feature": name, "mean_abs_shap": round(value, 5)} for name, value in importance]


def explain_prediction(model, feature_row, feature_columns=FEATURE_COLUMNS):
    """
    SHAP-explain a single prediction. `feature_row` is a 1-row DataFrame
    (or dict) with `feature_columns`. Returns a list of
    {"feature", "value", "shap_value"} sorted by |shap_value| descending
    — what actually pushed *this* prediction up or down.
    """
    if isinstance(feature_row, dict):
        feature_row = pd.DataFrame([feature_row])
    feature_row = feature_row[feature_columns]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(feature_row)[0]

    contributions = [
        {
            "feature": name,
            "value": round(float(feature_row.iloc[0][name]), 5),
            "shap_value": round(float(shap_value), 5),
        }
        for name, shap_value in zip(feature_columns, shap_values)
    ]
    contributions.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
    return contributions


def save_model_bundle(model, feature_columns, metrics, shap_importance, path=MODEL_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bundle = {
        "model": model,
        "feature_columns": feature_columns,
        "test_metrics": metrics,
        "shap_importance": shap_importance,
    }
    joblib.dump(bundle, path)
    return path


def load_model_bundle(path=MODEL_PATH):
    return joblib.load(path)


def main():
    df = load_feature_matrix()
    train_df, test_df = temporal_train_test_split(df)
    print(f"[model] train rows: {len(train_df)} ({train_df['Date'].min()} to {train_df['Date'].max()})")
    print(f"[model] test rows:  {len(test_df)} ({test_df['Date'].min()} to {test_df['Date'].max()})")

    model = train_model(train_df)
    metrics = evaluate_model(model, test_df)
    print("[model] test metrics:", metrics)

    shap_importance = compute_shap_importance(model, test_df)
    print("[model] top SHAP features:", shap_importance[:5])

    path = save_model_bundle(model, FEATURE_COLUMNS, metrics, shap_importance)
    print(f"[model] saved model bundle to {path}")


if __name__ == "__main__":
    main()
