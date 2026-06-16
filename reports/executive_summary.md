# Executive Summary — Diamond Retail Price Intelligence
_Generated automatically by `pipeline.py` on 2026-06-16 11:01_

## 1. Data Quality
- Removed 146 exact duplicate rows.
- Removed 19 rows with an impossible 0mm dimension.
- Removed 3 rows with implausible dimensions (>15mm, almost certainly decimal-place data-entry errors).
- Removed 0 rows with an out-of-range depth%.
- Rows before cleaning: 53940 | after cleaning: 53772 (168 removed, 0.31%).

## 2. Predictive Model Performance
| Model | R² | RMSE (USD) | MAE (USD) |
|---|---|---|---|
| Linear Regression | 0.9021 | 1,232.91 | 854.99 |
| Decision Tree | 0.9765 | 604.22 | 327.51 |
| Random Forest **(best)** | 0.9819 | 530.0 | 276.74 |

The **Random Forest** model explains **98.2%** of price variance, with a typical prediction error of about **$277** per stone.

## 3. Retail Market Segments (discovered via KMeans)
| segment_name      |   inventory_count |   avg_carat |   avg_price |   avg_quality_score |   avg_price_per_carat |
|:------------------|------------------:|------------:|------------:|--------------------:|----------------------:|
| Everyday Elegance |             15156 |        0.49 |     1266.15 |               11.34 |               2415.24 |
| Classic Statement |             16288 |        0.46 |     1571.35 |               15.26 |               3163.88 |
| Premium Showcase  |             13672 |        1.13 |     5165.95 |                9.85 |               4487.6  |
| Signature Luxury  |              8656 |        1.45 |    11087.4  |               12.69 |               7634.78 |

The most valuable discovered segment is **Signature Luxury**, while **Everyday Elegance** represents the volume/entry-level tier.

## 4. Smart-Buy Deal Intelligence
- Out of **53,772** inventory records, the model flags **12,760** (23.7%) as **Smart Buys** — priced meaningfully below what their attributes predict.
- **11,595** (21.6%) are **Premium-Priced** (likely brand/boutique markup rather than a bargain).

### Top 10 Smart-Buy Recommendations

|   carat | cut     | color   | clarity   |   price |   predicted_price |   value_score | deal_label   |
|--------:|:--------|:--------|:----------|--------:|------------------:|--------------:|:-------------|
|    1.27 | Premium | H       | SI2       |    2845 |           5405.56 |        0.4737 | Smart Buy    |
|    1.03 | Fair    | E       | I1        |    1262 |           2182.94 |        0.4219 | Smart Buy    |
|    1.5  | Good    | G       | I1        |    3179 |           5119.01 |        0.379  | Smart Buy    |
|    1.05 | Ideal   | I       | VS2       |    3428 |           5366.82 |        0.3613 | Smart Buy    |
|    1.2  | Ideal   | G       | VS1       |    5766 |           8988.93 |        0.3585 | Smart Buy    |
|    0.92 | Ideal   | D       | SI2       |    2840 |           4395.3  |        0.3539 | Smart Buy    |
|    1.01 | Fair    | D       | SI2       |    3003 |           4638    |        0.3525 | Smart Buy    |
|    1.66 | Premium | I       | SI2       |    5310 |           8174.39 |        0.3504 | Smart Buy    |
|    1.5  | Premium | D       | I1        |    3780 |           5792.48 |        0.3474 | Smart Buy    |
|    1.23 | Ideal   | G       | SI2       |    3788 |           5784.17 |        0.3451 | Smart Buy    |

## 5. Business Conclusions
- Carat weight and overall quality (cut + color + clarity) are the dominant price drivers — confirming textbook diamond-pricing theory with real transaction data.
- Roughly 1 in 3 stones in this inventory is mispriced relative to its attributes in *either* direction, suggesting real arbitrage opportunity for a buyer using model-assisted pricing instead of sticker price alone.
- A retailer could operationalize this pipeline as a live pricing-QA tool: flag any new inventory item whose listed price deviates >5% from the model's estimate for manual review before it goes on the floor.