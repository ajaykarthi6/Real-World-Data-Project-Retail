"""
segmentation.py
----------------
Stage 3 of the pipeline: unsupervised market segmentation.

A retail jeweler doesn't think in raw carat/price numbers -- they think in
merchandising tiers ("budget", "signature", "luxury", ...) used for window
displays, pricing tables and sales-staff training. Here we *discover* those
tiers directly from the data with KMeans rather than hand-picking price
cutoffs, then translate each cluster into a human-readable persona.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from style import PALETTE, BG, TEXT, apply_theme, style_ax, savefig

VIS_DIR = Path(__file__).resolve().parents[1] / "visuals"
OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "outputs" / "diamonds_segmented.csv"

FEATURES = ["carat", "price_per_carat", "quality_score"]
N_CLUSTERS = 4


def fit_segments(df: pd.DataFrame, k: int = N_CLUSTERS, random_state: int = 42):
    X = df[FEATURES].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = km.fit_predict(X_scaled)

    df = df.copy()
    df["segment_id"] = labels
    return df, km, scaler


def name_segments(df: pd.DataFrame) -> dict:
    """Rank clusters by mean price and assign retail-friendly persona names."""
    profile = df.groupby("segment_id")[["price", "carat", "quality_score", "price_per_carat"]].mean()
    profile = profile.sort_values("price")

    names = ["Everyday Elegance", "Classic Statement", "Premium Showcase", "Signature Luxury"]
    # if k != 4 this still degrades gracefully by cycling names
    name_map = {seg_id: names[i % len(names)] for i, seg_id in enumerate(profile.index)}
    return name_map


def fig_segment_scatter(df: pd.DataFrame, name_map: dict):
    fig, ax = plt.subplots(figsize=(9, 6.5))
    sample = df.sample(min(7000, len(df)), random_state=1)

    for i, seg_id in enumerate(sorted(name_map, key=lambda s: list(name_map).index(s))):
        sub = sample[sample.segment_id == seg_id]
        ax.scatter(
            sub["carat"], sub["price"], s=10, alpha=0.55,
            color=PALETTE[i % len(PALETTE)], label=name_map[seg_id], linewidths=0,
        )
    style_ax(ax, "Discovered Retail Segments (KMeans on carat, price/carat, quality)",
              "Carat", "Price (USD)")
    legend = ax.legend(title="Segment", frameon=True, loc="upper left")
    legend.get_title().set_color(TEXT)
    savefig(fig, VIS_DIR / "07_market_segments.png")


def fig_segment_profile(df: pd.DataFrame, name_map: dict):
    profile = df.groupby("segment_id")[["carat", "price", "quality_score", "price_per_carat"]].mean()
    profile.index = [name_map[i] for i in profile.index]
    profile = profile.sort_values("price")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].barh(profile.index, profile["price"], color=PALETTE[:len(profile)])
    style_ax(axes[0], "Average Price by Segment", "Average price (USD)", "")

    axes[1].barh(profile.index, profile["carat"], color=PALETTE[:len(profile)])
    style_ax(axes[1], "Average Carat by Segment", "Average carat", "")

    fig.suptitle("Segment Personas at a Glance", color=TEXT, fontsize=15, y=1.04)
    savefig(fig, VIS_DIR / "08_segment_profiles.png")


def segment_summary_table(df: pd.DataFrame, name_map: dict) -> pd.DataFrame:
    summary = (
        df.assign(segment_name=df["segment_id"].map(name_map))
        .groupby("segment_name")
        .agg(
            inventory_count=("price", "size"),
            avg_carat=("carat", "mean"),
            avg_price=("price", "mean"),
            avg_quality_score=("quality_score", "mean"),
            avg_price_per_carat=("price_per_carat", "mean"),
        )
        .sort_values("avg_price")
        .round(2)
    )
    return summary


def run(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    apply_theme()
    segmented, km, scaler = fit_segments(df)
    name_map = name_segments(segmented)
    segmented["segment_name"] = segmented["segment_id"].map(name_map)

    fig_segment_scatter(segmented, name_map)
    fig_segment_profile(segmented, name_map)

    summary = segment_summary_table(segmented, name_map)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    segmented.to_csv(OUT_PATH, index=False)

    print(summary.to_string())
    print(f"\nSegmented dataset written to: {OUT_PATH}")
    return segmented, summary


if __name__ == "__main__":
    df = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "processed" / "diamonds_processed.csv")
    run(df)
