"""
preprocessing.py
-----------------
Stage 1 of the pipeline: turn the raw, messy retail dataset into a clean,
analysis-ready structured dataset.

Real-world data quality issues handled here (found by inspecting the raw
file before writing this script):
  * 20 records have a physically impossible 0mm dimension (x, y, or z) --
    a diamond cannot have zero length/width/depth. These are dropped.
  * 3 records have a dimension >15mm while every comparable record for
    that carat weight is <10mm -- classic decimal-place data-entry errors
    (e.g. 58.90 entered instead of 5.89). These are dropped rather than
    guessed-and-corrected, since silently "fixing" financial/retail data
    is its own risk.
  * Duplicate rows are removed.

Feature engineering performed:
  * quality_score   -- a single ordinal score (1-20) blending cut, color
                        and clarity grades, so "overall quality" can be
                        used as one numeric feature instead of three
                        categorical ones.
  * volume_mm3      -- x * y * z, a proxy for physical size.
  * price_per_carat -- the retail metric jewelers actually price against.
  * carat_segment   -- common retail carat-weight buckets used in jewelry
                        pricing tables (e.g. "0.50-0.99").
"""

import pandas as pd
from pathlib import Path

from style import CUT_ORDER, COLOR_ORDER, CLARITY_ORDER

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "diamonds_raw.csv"
OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "diamonds_processed.csv"
LOG_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "data_cleaning_log.txt"

CARAT_BINS = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 100]
CARAT_LABELS = ["0.20-0.49", "0.50-0.99", "1.00-1.49", "1.50-1.99", "2.00-2.99", "3.00+"]


def load_raw() -> pd.DataFrame:
    return pd.read_csv(RAW_PATH)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    log = []
    n0 = len(df)

    dupes = df.duplicated().sum()
    df = df.drop_duplicates().reset_index(drop=True)
    log.append(f"Removed {dupes} exact duplicate rows.")

    zero_dim = (df.x == 0) | (df.y == 0) | (df.z == 0)
    log.append(f"Removed {zero_dim.sum()} rows with an impossible 0mm dimension.")
    df = df[~zero_dim]

    bad_dim = (df.x > 15) | (df.y > 15) | (df.z > 15)
    log.append(f"Removed {bad_dim.sum()} rows with implausible dimensions (>15mm, "
               f"almost certainly decimal-place data-entry errors).")
    df = df[~bad_dim]

    bad_depth = (df.depth < 40) | (df.depth > 80)
    log.append(f"Removed {bad_depth.sum()} rows with an out-of-range depth%.")
    df = df[~bad_depth]

    df = df.reset_index(drop=True)
    log.append(f"Rows before cleaning: {n0} | after cleaning: {len(df)} "
               f"({n0 - len(df)} removed, {(n0 - len(df)) / n0:.2%}).")
    return df, log


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    cut_map = {v: i + 1 for i, v in enumerate(CUT_ORDER)}        # 1..5
    color_map = {v: i + 1 for i, v in enumerate(COLOR_ORDER)}    # 1..7
    clarity_map = {v: i + 1 for i, v in enumerate(CLARITY_ORDER)}  # 1..8

    df["cut_score"] = df["cut"].map(cut_map)
    df["color_score"] = df["color"].map(color_map)
    df["clarity_score"] = df["clarity"].map(clarity_map)
    df["quality_score"] = df["cut_score"] + df["color_score"] + df["clarity_score"]

    df["volume_mm3"] = df["x"] * df["y"] * df["z"]
    df["price_per_carat"] = df["price"] / df["carat"]
    df["carat_segment"] = pd.cut(df["carat"], bins=CARAT_BINS, labels=CARAT_LABELS)

    return df


def run() -> pd.DataFrame:
    raw = load_raw()
    cleaned, log = clean(raw)
    structured = engineer_features(cleaned)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    structured.to_csv(OUT_PATH, index=False)
    LOG_PATH.write_text("DATA CLEANING LOG\n=================\n" + "\n".join(f"- {l}" for l in log) + "\n")

    print("\n".join(log))
    print(f"\nStructured dataset written to: {OUT_PATH}")
    return structured


if __name__ == "__main__":
    run()
