"""
deal_scorer.py
--------------
Stage 5 of the pipeline -- the creative centerpiece.

Most student projects stop at "predict the price." Here we go one step
further and turn the trained price model into a retail *decision tool*:

    Value Score = (Model-Predicted Price - Actual Price) / Model-Predicted Price

If a diamond's actual price is meaningfully BELOW what its attributes say
it should cost, the model has flagged a "smart buy" -- the same logic
real e-commerce deal-finders (camelcamelcamel, hotel-price trackers, etc.)
use, just applied to retail jewelry. If the actual price is ABOVE the
model's estimate, it's flagged as "premium-priced" (likely a brand /
boutique markup, not a bargain).

Output: a ranked "Smart Buy" leaderboard a buyer could act on directly.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from style import ACCENT, ACCENT2, ACCENT3, BG, TEXT, apply_theme, style_ax, savefig
from modeling import FEATURES

ROOT = Path(__file__).resolve().parents[1]
VIS_DIR = ROOT / "visuals"
OUT_PATH = ROOT / "data" / "outputs" / "smart_buy_leaderboard.csv"


def score_deals(df: pd.DataFrame, model) -> pd.DataFrame:
    df = df.copy()
    df["predicted_price"] = model.predict(df[FEATURES])
    df["value_score"] = (df["predicted_price"] - df["price"]) / df["predicted_price"]
    df["deal_label"] = pd.cut(
        df["value_score"],
        bins=[-np.inf, -0.05, 0.05, np.inf],
        labels=["Premium-Priced", "Fairly Priced", "Smart Buy"],
    )
    return df


def fig_value_score_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = {"Premium-Priced": ACCENT3, "Fairly Priced": ACCENT, "Smart Buy": ACCENT2}
    for label, color in colors.items():
        sub = df[df.deal_label == label]
        ax.hist(sub["value_score"], bins=60, alpha=0.7, label=label, color=color)
    style_ax(ax, "Value Score Distribution Across Inventory", "Value score  (positive = underpriced)", "Count")
    legend = ax.legend(frameon=True)
    for t in legend.get_texts():
        t.set_color(TEXT)
    savefig(fig, VIS_DIR / "12_value_score_distribution.png")


def fig_top_deals(df: pd.DataFrame, top_n: int = 15):
    top = df.sort_values("value_score", ascending=False).head(top_n).iloc[::-1]
    labels = [f"{c} | {cl} | {co} | {cr:.2f}ct" for c, cl, co, cr in
              zip(top["cut"], top["clarity"], top["color"], top["carat"])]

    fig, ax = plt.subplots(figsize=(9, 7.5))
    y = np.arange(len(top))
    ax.barh(y, top["predicted_price"], color="#30363d", label="Model-predicted price")
    ax.barh(y, top["price"], color=ACCENT2, label="Actual price", height=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    style_ax(ax, f"Top {top_n} Smart-Buy Recommendations", "Price (USD)", "")
    legend = ax.legend(frameon=True, loc="lower right")
    for t in legend.get_texts():
        t.set_color(TEXT)
    savefig(fig, VIS_DIR / "13_top_smart_buys.png")


def leaderboard(df: pd.DataFrame, top_n: int = 25) -> pd.DataFrame:
    cols = ["carat", "cut", "color", "clarity", "price", "predicted_price", "value_score", "deal_label"]
    board = (
        df[cols]
        .sort_values("value_score", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
        .round({"predicted_price": 2, "value_score": 4})
    )
    return board


def run(df: pd.DataFrame, model) -> pd.DataFrame:
    apply_theme()
    scored = score_deals(df, model)

    fig_value_score_distribution(scored)
    fig_top_deals(scored)

    board = leaderboard(scored)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    board.to_csv(OUT_PATH, index=False)

    label_counts = scored["deal_label"].value_counts()
    print("Deal label breakdown:")
    print(label_counts.to_string())
    print(f"\nTop smart-buy leaderboard written to: {OUT_PATH}")

    return scored, board


if __name__ == "__main__":
    import joblib
    df = pd.read_csv(ROOT / "data" / "processed" / "diamonds_processed.csv")
    model = joblib.load(ROOT / "data" / "outputs" / "best_price_model.joblib")
    run(df, model)
