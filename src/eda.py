"""
eda.py
------
Stage 2 of the pipeline: exploratory data analysis.

Generates a set of dark-themed visualizations that answer the core
retail questions a jewelry buyer/merchandiser would actually ask:
  1. What drives price the most?
  2. How is inventory distributed across quality grades?
  3. Where is the "sweet spot" between size and price?
  4. How does quality (cut/color/clarity) affect price per carat?
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from style import (
    ACCENT, ACCENT2, ACCENT3, ACCENT4, BG, MUTED, TEXT,
    CUT_ORDER, COLOR_ORDER, CLARITY_ORDER, apply_theme, style_ax, savefig,
)

VIS_DIR = Path(__file__).resolve().parents[1] / "visuals"


def fig_price_distribution(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    sns.histplot(df["price"], bins=60, color=ACCENT, ax=axes[0], edgecolor=BG)
    style_ax(axes[0], "Price Distribution", "Price (USD)", "Count")

    sns.histplot(np.log1p(df["price"]), bins=60, color=ACCENT3, ax=axes[1], edgecolor=BG)
    style_ax(axes[1], "Log-Price Distribution\n(right-skew corrected)", "log(1 + Price)", "Count")

    fig.suptitle("Diamond Retail Pricing — Distribution Overview", color=TEXT, fontsize=15, y=1.03)
    savefig(fig, VIS_DIR / "01_price_distribution.png")


def fig_carat_vs_price(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8.5, 6))
    sample = df.sample(min(6000, len(df)), random_state=42)
    scatter = ax.scatter(
        sample["carat"], sample["price"], c=sample["quality_score"],
        cmap="viridis", s=10, alpha=0.6, linewidths=0,
    )
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Quality score (cut+color+clarity)", color=MUTED)
    cbar.ax.yaxis.set_tick_params(color=MUTED)
    cbar.outline.set_edgecolor(MUTED)
    style_ax(ax, "Carat vs. Price, Colored by Overall Quality", "Carat", "Price (USD)")
    savefig(fig, VIS_DIR / "02_carat_vs_price.png")


def fig_quality_breakdown(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    cut_counts = df["cut"].value_counts().reindex(CUT_ORDER)
    axes[0].bar(cut_counts.index, cut_counts.values, color=ACCENT)
    style_ax(axes[0], "Inventory by Cut Grade", "", "Count")
    axes[0].tick_params(axis="x", rotation=30)

    color_counts = df["color"].value_counts().reindex(COLOR_ORDER)
    axes[1].bar(color_counts.index, color_counts.values, color=ACCENT4)
    style_ax(axes[1], "Inventory by Color Grade\n(D = best, J = worst)", "", "Count")

    clarity_counts = df["clarity"].value_counts().reindex(CLARITY_ORDER)
    axes[2].bar(clarity_counts.index, clarity_counts.values, color=ACCENT2)
    style_ax(axes[2], "Inventory by Clarity Grade\n(IF = best, I1 = worst)", "", "Count")
    axes[2].tick_params(axis="x", rotation=30)

    fig.suptitle("Retail Inventory Composition by Quality Grade", color=TEXT, fontsize=15, y=1.05)
    savefig(fig, VIS_DIR / "03_quality_breakdown.png")


def fig_price_per_carat_by_quality(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    order = CLARITY_ORDER
    sns.boxplot(
        data=df, x="clarity", y="price_per_carat", order=order,
        ax=ax, color=ACCENT, fliersize=2,
        boxprops=dict(alpha=0.85), medianprops=dict(color="#f0c419", linewidth=2),
    )
    style_ax(ax, "Price-per-Carat by Clarity Grade", "Clarity (worst -> best)", "Price per Carat (USD)")
    savefig(fig, VIS_DIR / "04_price_per_carat_by_clarity.png")


def fig_correlation_heatmap(df: pd.DataFrame):
    cols = ["carat", "depth", "table", "price", "volume_mm3",
            "cut_score", "color_score", "clarity_score", "quality_score", "price_per_carat"]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="mako", ax=ax,
        cbar_kws={"label": "Correlation"}, linewidths=0.5, linecolor=BG,
        annot_kws={"color": "white", "size": 8},
    )
    ax.set_title("Feature Correlation Matrix", color=TEXT, pad=14, fontsize=14, fontweight="bold")
    ax.tick_params(colors=MUTED)
    savefig(fig, VIS_DIR / "05_correlation_heatmap.png")


def fig_carat_segment_value(df: pd.DataFrame):
    seg = (
        df.groupby("carat_segment", observed=True)
        .agg(avg_price=("price", "mean"), count=("price", "size"))
        .reset_index()
    )
    fig, ax1 = plt.subplots(figsize=(9, 5.5))
    bars = ax1.bar(seg["carat_segment"].astype(str), seg["avg_price"], color=ACCENT3, alpha=0.9)
    style_ax(ax1, "Average Price & Inventory Volume by Carat Segment", "Carat segment", "Average price (USD)")

    ax2 = ax1.twinx()
    ax2.plot(seg["carat_segment"].astype(str), seg["count"], color=ACCENT, marker="o", linewidth=2)
    ax2.set_ylabel("Inventory count", color=ACCENT)
    ax2.tick_params(axis="y", colors=ACCENT)
    ax2.spines["right"].set_color(ACCENT)
    ax2.set_facecolor("none")

    savefig(fig, VIS_DIR / "06_carat_segment_value.png")


def run(df: pd.DataFrame):
    apply_theme()
    VIS_DIR.mkdir(parents=True, exist_ok=True)

    fig_price_distribution(df)
    fig_carat_vs_price(df)
    fig_quality_breakdown(df)
    fig_price_per_carat_by_quality(df)
    fig_correlation_heatmap(df)
    fig_carat_segment_value(df)

    print(f"6 EDA charts written to: {VIS_DIR}")


if __name__ == "__main__":
    df = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "processed" / "diamonds_processed.csv")
    run(df)
