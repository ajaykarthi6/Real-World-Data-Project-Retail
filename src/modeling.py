"""
modeling.py
-----------
Stage 4 of the pipeline: end-to-end supervised prediction.

Task: predict retail price from physical/quality attributes -- the
single most useful prediction for a jeweler pricing new inventory or
appraising a trade-in.

Three models are trained and compared head-to-head, mirroring how a
real evaluation would be reported (not just picking one algorithm and
hoping):
  1. Linear Regression       -- interpretable baseline
  2. Decision Tree Regressor -- captures non-linearity, easy to explain
  3. Random Forest Regressor -- typically the strongest of the three

Metrics reported: R^2, RMSE, MAE on a held-out test set.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

import matplotlib.pyplot as plt
from style import ACCENT, ACCENT2, ACCENT3, BG, TEXT, apply_theme, style_ax, savefig

ROOT = Path(__file__).resolve().parents[1]
VIS_DIR = ROOT / "visuals"
MODEL_DIR = ROOT / "data" / "outputs"
METRICS_PATH = MODEL_DIR / "model_metrics.json"

FEATURES = ["carat", "depth", "table", "cut_score", "color_score", "clarity_score"]
TARGET = "price"

MODELS = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=150, max_depth=14, random_state=42, n_jobs=-1),
}


def split_data(df: pd.DataFrame):
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def evaluate(model, X_test, y_test) -> dict:
    preds = model.predict(X_test)
    return {
        "R2": round(r2_score(y_test, preds), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_test, preds))), 2),
        "MAE": round(mean_absolute_error(y_test, preds), 2),
    }


def fig_model_comparison(results: dict):
    names = list(results.keys())
    r2s = [results[n]["R2"] for n in names]
    rmses = [results[n]["RMSE"] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = [ACCENT, ACCENT3, ACCENT2]

    axes[0].bar(names, r2s, color=colors)
    style_ax(axes[0], "Model Comparison — R² (higher is better)", "", "R²")
    axes[0].set_ylim(0, 1)
    for i, v in enumerate(r2s):
        axes[0].text(i, v + 0.02, f"{v:.3f}", ha="center", color=TEXT, fontsize=10)

    axes[1].bar(names, rmses, color=colors)
    style_ax(axes[1], "Model Comparison — RMSE (lower is better)", "", "RMSE (USD)")
    for i, v in enumerate(rmses):
        axes[1].text(i, v + max(rmses) * 0.02, f"${v:,.0f}", ha="center", color=TEXT, fontsize=10)

    fig.suptitle("Predictive Model Benchmark — Diamond Price Prediction", color=TEXT, fontsize=15, y=1.05)
    savefig(fig, VIS_DIR / "09_model_comparison.png")


def fig_feature_importance(model, feature_names):
    importances = model.feature_importances_
    order = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.barh(
        [feature_names[i] for i in order][::-1],
        [importances[i] for i in order][::-1],
        color=ACCENT,
    )
    style_ax(ax, "What Drives Price? — Random Forest Feature Importance", "Importance", "")
    savefig(fig, VIS_DIR / "10_feature_importance.png")


def fig_predicted_vs_actual(model, X_test, y_test):
    preds = model.predict(X_test)
    fig, ax = plt.subplots(figsize=(7.5, 7))
    sample_idx = np.random.RandomState(0).choice(len(y_test), size=min(4000, len(y_test)), replace=False)
    ax.scatter(
        np.array(y_test)[sample_idx], np.array(preds)[sample_idx],
        s=10, alpha=0.4, color=ACCENT, linewidths=0,
    )
    lims = [0, max(y_test.max(), preds.max())]
    ax.plot(lims, lims, color=ACCENT3, linewidth=1.5, linestyle="--", label="Perfect prediction")
    style_ax(ax, "Predicted vs. Actual Price (Random Forest, test set)", "Actual price (USD)", "Predicted price (USD)")
    legend = ax.legend(frameon=True)
    legend.get_texts()[0].set_color(TEXT)
    savefig(fig, VIS_DIR / "11_predicted_vs_actual.png")


def run(df: pd.DataFrame):
    apply_theme()
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = split_data(df)

    results = {}
    fitted = {}
    for name, model in MODELS.items():
        model.fit(X_train, y_train)
        results[name] = evaluate(model, X_test, y_test)
        fitted[name] = model
        print(f"{name:18s} -> {results[name]}")

    best_name = max(results, key=lambda n: results[n]["R2"])
    best_model = fitted[best_name]
    print(f"\nBest model: {best_name} (R2={results[best_name]['R2']})")

    fig_model_comparison(results)
    if hasattr(best_model, "feature_importances_"):
        fig_feature_importance(best_model, FEATURES)
    fig_predicted_vs_actual(best_model, X_test, y_test)

    METRICS_PATH.write_text(json.dumps({"results": results, "best_model": best_name}, indent=2))
    joblib.dump(best_model, MODEL_DIR / "best_price_model.joblib", compress=3)

    return best_model, results, best_name, (X_train, X_test, y_train, y_test)


if __name__ == "__main__":
    df = pd.read_csv(ROOT / "data" / "processed" / "diamonds_processed.csv")
    run(df)
