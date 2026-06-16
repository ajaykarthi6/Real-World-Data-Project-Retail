# 💎 Diamond Retail Price Intelligence

**An end-to-end retail data science project** — cleaning real transaction data, predicting fair market price, discovering merchandising segments, and building a "Smart Buy" deal-finder on top of the model, the way a modern e-commerce pricing team actually would.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.0-150458?style=flat-square&logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-3fb950?style=flat-square)

---

## 🎯 Why this project is different

Most "predict the price" student projects stop at a single regression score. This one is built like an actual retail analytics deliverable, with **four connected outputs**, not one:

| # | Question a real jeweler/retailer asks | What this project delivers |
|---|---|---|
| 1 | "Is my inventory data even trustworthy?" | An automated data-cleaning stage that finds and documents physically impossible records (0mm stones, decimal-entry typos) |
| 2 | "What actually drives the price I should charge?" | A 3-model benchmark (Linear Regression → Decision Tree → Random Forest) with feature-importance ranking |
| 3 | "How should I group inventory for merchandising?" | Unsupervised KMeans segmentation that *discovers* four natural retail tiers — no hand-picked cutoffs |
| 4 | "Which specific items are mispriced right now?" | A **Smart-Buy Score** that flags underpriced inventory the same way deal-tracking sites flag bargains — turning the price model into a decision tool, not just a metric |

---

## 🗂️ Dataset

[`diamonds`](https://github.com/mwaskom/seaborn-data) — **53,940 real retail transactions** of round-cut diamonds, each with its physical and quality attributes and the price it actually sold for. This is the same dataset famously used to teach diamond-pricing economics (originally distributed with R's `ggplot2`).

| Column | Meaning |
|---|---|
| `carat` | Weight of the diamond |
| `cut`, `color`, `clarity` | The three quality grades jewelers use to price a stone |
| `depth`, `table` | Cut proportions (%) |
| `price` | Price in USD — **the target variable** |
| `x`, `y`, `z` | Physical dimensions in mm |

Both the **raw** file (`data/raw/diamonds_raw.csv`, untouched) and the **structured/cleaned** file (`data/processed/diamonds_processed.csv`, after cleaning + feature engineering) are included in this repo, alongside every intermediate model output.

---

## 🧹 Stage 1 — Data Cleaning (real issues, not synthetic ones)

Inspecting the raw file surfaced genuine retail data-quality problems before any modeling happened:

- **19 records** had a **0mm dimension** — physically impossible for a real stone.
- **3 records** had a dimension **>15mm** while every comparable stone of that carat weight was under 10mm — classic decimal-point data-entry errors (e.g. `58.90` typed instead of `5.89`).
- **146 exact duplicate** rows.

All are documented automatically in [`data/processed/data_cleaning_log.txt`](data/processed/data_cleaning_log.txt) and removed (0.31% of the data) rather than guessed-and-imputed, since silently "fixing" pricing data is a risk of its own in a retail context.

**Feature engineering** added: `quality_score` (a single ordinal blend of cut/color/clarity), `price_per_carat` (the metric jewelers actually price against), `volume_mm3`, and retail-standard `carat_segment` buckets.

---

## 📊 Stage 2 — Exploratory Data Analysis

<p align="center">
  <img src="visuals/02_carat_vs_price.png" width="480">
  <img src="visuals/05_correlation_heatmap.png" width="380">
</p>

Six charts in [`visuals/`](visuals/) cover price distribution, carat-vs-price colored by quality, inventory composition by quality grade, price-per-carat by clarity, the full correlation matrix, and average price/volume by carat segment.

---

## 🏷️ Stage 3 — Market Segmentation (unsupervised)

Rather than hand-picking price cutoffs, **KMeans clustering** on carat, price-per-carat, and quality score *discovers* four natural retail tiers directly from the data:

| Segment | Inventory | Avg. Carat | Avg. Price | Persona |
|---|---|---|---|---|
| Everyday Elegance | 15,156 | 0.49 | $1,266 | Volume / entry-level |
| Classic Statement | 16,288 | 0.46 | $1,571 | Higher quality at small carat |
| Premium Showcase | 13,672 | 1.13 | $5,166 | Mid-size, broad quality range |
| Signature Luxury | 8,656 | 1.45 | $11,087 | Flagship / high-margin tier |

<p align="center">
  <img src="visuals/07_market_segments.png" width="480">
  <img src="visuals/08_segment_profiles.png" width="380">
</p>

---

## 🤖 Stage 4 — Predictive Modeling

Three regressors were trained on an 80/20 split and benchmarked head-to-head:

| Model | R² | RMSE | MAE |
|---|---|---|---|
| Linear Regression (baseline) | 0.902 | $1,233 | $855 |
| Decision Tree | 0.977 | $604 | $328 |
| **Random Forest (best)** | **0.982** | **$530** | **$277** |

The Random Forest explains **98.2% of price variance**, with a typical prediction error of about **$277 per stone** — and confirms textbook diamond economics with real data: carat weight is by far the dominant price driver, followed by clarity and color.

<p align="center">
  <img src="visuals/09_model_comparison.png" width="480">
  <img src="visuals/10_feature_importance.png" width="380">
</p>

---

## 💸 Stage 5 — Smart-Buy Deal Intelligence (the creative twist)

The trained price model is turned into a **value score**:

```
value_score = (model_predicted_price − actual_price) / model_predicted_price
```

A positive score means a stone is priced *below* what its attributes say it should cost — the same logic behind deal-tracking tools like CamelCamelCamel, applied here to retail jewelry pricing.

- **23.7%** of inventory is flagged as a **Smart Buy** (underpriced relative to attributes)
- **21.6%** is flagged **Premium-Priced** (likely brand/boutique markup, not a bargain)
- The remainder is **Fairly Priced**

<p align="center">
  <img src="visuals/13_top_smart_buys.png" width="460">
</p>

The full ranked leaderboard is in [`data/outputs/smart_buy_leaderboard.csv`](data/outputs/smart_buy_leaderboard.csv).

---

## 📝 Auto-Generated Executive Summary

Every pipeline run regenerates [`reports/executive_summary.md`](reports/executive_summary.md) — a written report combining the cleaning log, model benchmark, segment table, and top deal recommendations into a single business-readable document, the same way a real analytics handoff would.

---

## 🏗️ Project Structure

```
diamond-retail-intelligence/
├── data/
│   ├── raw/                  # Untouched source data
│   ├── processed/            # Cleaned + feature-engineered data
│   └── outputs/              # Model artifact, metrics, segmented data, leaderboard
├── src/
│   ├── style.py               # Shared dark-theme visual config
│   ├── preprocessing.py        # Stage 1: cleaning + feature engineering
│   ├── eda.py                  # Stage 2: exploratory visualizations
│   ├── segmentation.py         # Stage 3: KMeans retail segments
│   ├── modeling.py             # Stage 4: price prediction benchmark
│   ├── deal_scorer.py          # Stage 5: Smart-Buy scoring engine
│   └── pipeline.py             # Orchestrates all 5 stages end-to-end
├── visuals/                    # 13 dark-themed charts
├── reports/                    # Auto-generated executive summary
├── requirements.txt
└── LICENSE
```

## ▶️ Running it yourself

```bash
pip install -r requirements.txt
python3 src/pipeline.py
```

This regenerates every processed file, chart, model, and report from the raw CSV in one command — a fully reproducible pipeline, not a one-off notebook.

---

## 🔑 Key Business Conclusions

- **Carat weight dominates price**, confirming textbook diamond-pricing theory with real transaction data — clarity and color matter, but far less.
- Close to **1 in 2 stones** in this inventory is mispriced relative to its attributes in *either* direction, which is real arbitrage opportunity for a buyer using model-assisted pricing instead of sticker price alone.
- This pipeline could be operationalized as a **live pricing-QA tool**: flag any new inventory item whose listed price deviates meaningfully from the model's estimate for manual review before it goes on the sales floor.

---

## 🧰 Tech Stack

`pandas` · `numpy` · `scikit-learn` (Linear Regression, Decision Tree, Random Forest, KMeans) · `matplotlib` / `seaborn` (custom dark theme) · `joblib`

---

*Built as a real-world applied data science project — domain: Retail.*
