# Smart-Agri — Mandi Next-Day Price Prediction & Sell-Where Recommendation

> **Project brief:** Predict the **next day's prices for every mandi node**, then
> overlay a **suggestion layer** that tells the farmer **which mandi to sell to**,
> based on **distance, price and weather**.

This repository accompanies our paper. It started from
[`Benchmark gnn price prediction.ipynb`](Benchmark%20gnn%20price%20prediction.ipynb)
— a real but **under-performing** T-GCN / StemGNN graph-neural-network setup for
onion prices. We rebuilt the problem as a properly-evaluated **tabular forecasting +
recommendation** pipeline: a suite of stronger, cheaper, interpretable models, all
trained on the **same temporal split** as the benchmark notebook so the comparison is
fair — then added the farmer-facing "which mandi?" layer the brief actually asks for.

**Headline result:** on the same test period, our best model (LightGBM) cuts the
benchmark StemGNN's error by **~59% MAE** and **~59% MAPE** at the GNN's own 3-day
horizon — *despite* the GNN being scored on an easier, smoothed target. See
[Results vs the GNN benchmark](#7-results-vs-the-gnn-benchmark).

---

## Table of contents

1. [Repository layout](#1-repository-layout)
2. [Quick start](#2-quick-start)
3. [The data](#3-the-data)
4. [Methodology — and the one thing the benchmark got wrong](#4-methodology--and-the-one-thing-the-benchmark-got-wrong)
5. [Feature engineering (in detail)](#5-feature-engineering-in-detail)
6. [Models we trained — and the feature set each one uses](#6-models-we-trained--and-the-feature-set-each-one-uses)
7. [Results](#7-results)
8. [Results vs the GNN benchmark](#8-results-vs-the-gnn-benchmark)
9. [Feature importance](#9-feature-importance)
10. [The recommendation layer](#10-the-recommendation-layer)
11. [Reproducing the results](#11-reproducing-the-results)
12. [Artifacts inventory](#12-artifacts-inventory)
13. [Roadmap](#13-roadmap)

---

## 1. Repository layout

```
smart-agri/
├── README.md
├── requirements.txt
├── .gitignore
├── Benchmark gnn price prediction.ipynb   # the GNN benchmark (T-GCN / StemGNN)
│
├── scripts/                               # all model + pipeline code
│   ├── data_utils.py                      #   load+merge, feature engineering, split, metrics, geo
│   ├── model_01_baselines.py              #   persistence / seasonal / rolling / Ridge / RandomForest
│   ├── model_02_lightgbm.py               #   gradient boosting — LightGBM (PRIMARY)
│   ├── model_05_xgboost.py                #   gradient boosting — XGBoost
│   ├── model_04_spatial_gbm.py            #   LightGBM + nearest-mandi features (GNN-lite)
│   ├── model_03_lstm.py                   #   RETIRED LSTM — reference only, not in run_all.py
│   ├── recommend.py                       #   farmer-facing "which mandi to sell to" layer
│   └── run_all.py                         #   train all models × {h1,h3} + write the leaderboard
│
├── data/                                  # the three source CSVs (git-ignored — see §11)
│   ├── final_modal_price.csv
│   ├── final_max_price.csv
│   └── final_min_price.csv
│
└── artifacts/                             # outputs
    ├── results.csv                        #   metrics, one row per model@horizon   (committed)
    ├── results.txt                        #   human-readable leaderboard           (committed)
    ├── full_run.log                       #   verbose training log of the ref run  (committed)
    ├── feat_importance_lightgbm.csv       #   LightGBM split-count importances      (committed)
    ├── feat_importance_xgboost.csv        #   XGBoost gain importances              (committed)
    └── *.joblib / *.pt                     #   trained model binaries (git-ignored — regenerate)
```

> **What's in git vs not:** the code, the benchmark notebook, this README, and the
> *small* result files (metrics, leaderboard, log, importances) are committed. The raw
> CSVs (~128 MB) and the trained model binaries (~1.1 GB) are **git-ignored** and
> regenerate from `scripts/run_all.py` — see [§11](#11-reproducing-the-results).

---

## 2. Quick start

```bash
pip install -r requirements.txt

# Train every model for both horizons (next-day + 3-day) and write the leaderboard.
# Do NOT pass a row limit — the CSVs are date-sorted, so a head-slice empties the
# post-2022 test set.
python scripts/run_all.py

# Recommendation for a farmer at a given location:
python scripts/recommend.py --lat 30.20 --lon 74.20 --topn 5 --max-distance 150 --quantity 10

# Dataset profile (shape, date range, #mandis, split sizes, missing-value counts):
python scripts/data_utils.py
```

`run_all.py` trains every model for horizons **1** and **3**, appends metrics to
[`artifacts/results.csv`](artifacts/results.csv), and writes a grouped leaderboard to
[`artifacts/results.txt`](artifacts/results.txt). A full reference run already exists in
those files (and the verbose log in [`artifacts/full_run.log`](artifacts/full_run.log))
— total wall-clock **~26 min** on an Apple-Silicon laptop.

> The scripts resolve `data/` and `artifacts/` relative to the project root, so run
> them from the repo root (e.g. `python scripts/run_all.py`), not from inside
> `scripts/`.

---

## 3. The data

Three CSVs that share an identical key + weather schema, merged on `(date, apmc)`:

| File | Rows | Adds |
|------|-----:|------|
| `data/final_modal_price.csv` | 623,275 | `modal_price` + geo + weather |
| `data/final_max_price.csv`   | 623,275 | `max_price` |
| `data/final_min_price.csv`   | 623,275 | `min_price` |

After the inner merge: **623,275 rows · 107 mandis · 2010-01-01 → 2025-12-12.**

Columns: `date, apmc, <price>, lat, lon, t2m, d2m, tp, wind_speed`

- **`apmc`** — mandi / market (Punjab APMCs); one onion-price time-series per mandi.
- **`lat, lon`** — mandi location (drives distance + spatial features).
- **Weather is inline** — `t2m` (2 m temperature), `d2m` (dew-point), `tp` (total
  precipitation), `wind_speed`. So *"distance, price **and** weather"* — every input
  the brief names — is already present; no external data needed.

**Target:** the next observed day's `modal_price` per mandi (`target_next_modal`), built
in [`scripts/data_utils.py`](scripts/data_utils.py) by shifting each mandi's series
forward one observed day. Targets further than `7 × horizon` calendar days ahead are
dropped as unreliable (gap-filtering against missing trading days).

---

## 4. Methodology — and the one thing the benchmark got wrong

Every model here uses the **exact temporal split from the GNN benchmark**, so the
numbers are directly comparable and no future prices leak:

| Split | Boundary | Rows (h=1) |
|-------|----------|-----------:|
| **train** | `date ≤ 2020-12-31` | 429,926 |
| **valid** | `2020-12-31 < date ≤ 2022-12-31` | 78,110 |
| **test**  | `date > 2022-12-31` | 115,132 |

> A random split would leak future prices into training — fatal for a forecasting
> task. We never use one.

### The smoothed-target trap

The benchmark applies a **7-day rolling average to *all* features, including the
prediction target** (`apply_smoothing(window=7)`), before training. That quietly
changes the task from *"predict the real price a farmer trades at tomorrow"* to
*"predict a 7-day average that overlaps the input window"* — which is far easier and
**inflates the reported metrics**. It is not a number a farmer can act on.

**We predict the RAW next-day price and never smooth the target.** Trend information is
still given to the models — but only through **leak-free rolling-mean *features***
(`modal_roll7_mean`, …). Smoothing as an *input* is fine; smoothing the *target* is not.
This means our task is *strictly harder* than the benchmark's, and we still win
([§8](#8-results-vs-the-gnn-benchmark)).

---

## 5. Feature engineering (in detail)

All features are built **per mandi, from past values only** (no look-ahead leakage), in
[`scripts/data_utils.py`](scripts/data_utils.py). The full engineered table has **38
numeric features** (+ the native categorical `apmc`, + 3 optional spatial features for
the GNN-lite model). Below, `p[t]` is a mandi's `modal_price` on its `t`-th observed day.

### 5.1 The 38 numeric features, by group

| # | Group | Features | Definition |
|--:|-------|----------|------------|
| 3 | **Raw prices** | `modal_price`, `max_price`, `min_price` | today's prices (model inputs, not the target) |
| 2 | **Geo** | `lat`, `lon` | static mandi coordinates |
| 4 | **Weather (raw)** | `t2m`, `d2m`, `tp`, `wind_speed` | temperature, dew-point, precipitation, wind |
| 4 | **Weather (smoothed)** | `t2m_roll3`, `d2m_roll3`, `tp_roll3`, `wind_speed_roll3` | trailing 3-day mean of each weather var (de-noise) |
| 4 | **Calendar** | `dayofweek`, `month`, `dayofyear`, `is_weekend` | raw date parts (`is_weekend = dow ≥ 5`) |
| 4 | **Cyclical** | `month_sin`, `month_cos`, `doy_sin`, `doy_cos` | `sin/cos(2π·month/12)`, `sin/cos(2π·doy/365)` — wrap-around seasonality |
| 6 | **Price lags** | `modal_lag{1,2,3,7,14,30}` | `p[t−L]` for `L ∈ {1,2,3,7,14,30}` |
| 3 | **Momentum** | `modal_diff1`, `modal_diff7`, `modal_pct1` | `p[t]−p[t−1]`, `p[t]−p[t−7]`, `(p[t]−p[t−1]) / p[t−1]` |
| 6 | **Rolling price stats** | `modal_roll{7,14,30}_mean`, `modal_roll{7,14,30}_std` | trailing-window mean (`min_periods=1`) & std (`min_periods=2`) — level + volatility |
| 2 | **Spread** | `price_spread`, `spread_pct` | `max−min`, and `(max−min) / modal` — intraday volatility |

**= 38 numeric features.**

### 5.2 The categorical feature

- **`apmc`** (the mandi identity, 107 levels) is passed to the boosters as a **native
  categorical** (`enable_categorical` / `categorical_feature`) — no one-hot blow-up. It
  lets a single global model learn each market's price-level offset. The linear/RF
  baselines drop it (they need numeric input).

### 5.3 The spatial "GNN-lite" features (+3)

The spatial GBM adds three columns that reproduce a T-GCN's core signal — *information
from nearby mandis* — as plain tabular features. For each row, among the **k = 5 nearest
mandis** (by haversine distance) that **traded on the same date**:

| Feature | Definition |
|---------|------------|
| `nbr_price_mean` | mean `modal_price` of those neighbours |
| `nbr_price_std`  | std of their `modal_price` (local price dispersion) |
| `nbr_dist_mean`  | mean distance to those neighbours |

Pairwise mandi distances are **precomputed once** (mandis are static), so this is cheap
over the full date range. This captures most of the spatial benefit a GNN learns while
staying interpretable and training in minutes.

### 5.4 The target

`target_next_modal[t] = p[t + horizon]` within each mandi (`horizon = 1` for next-day,
`= 3` to match the benchmark), **never smoothed**, gap-filtered so the target is at most
`7 × horizon` calendar days ahead.

### 5.5 Leakage guards baked in

- **Past-only construction.** Every lag/rolling/diff uses a backward window within the
  mandi group; nothing reads the prediction day's target.
- **`target_gap_days` is excluded from features.** It is derived from the future target
  date and is used *only* to filter rows, never as a model input.
- **`inf` → `NaN` → imputed.** Ratio features that divide by a zero lag price are
  replaced with `NaN` (not `inf`) and median-imputed, so they never poison a linear
  model's matmul or a tree's split search.
- **`min_periods`** on rolling stats keeps early rows usable without forward-filling.

---

## 6. Models we trained — and the feature set each one uses

Best-ROI-first. The boosters see **38 numeric + `apmc` (native categorical)**; the
spatial GBM adds the 3 neighbour features; the linear/RF baselines use the 38 numeric
only; the naïve baselines use a single column each. All metrics are on the **test set
(`date > 2022-12-31`)**.

| # | Model | Script | Feature set it uses | Notes |
|--:|-------|--------|---------------------|-------|
| 1a | `persistence_today` | `model_01_baselines.py` | `modal_price` (1) | "tomorrow ≈ today" — no training |
| 1b | `seasonal_naive_7d` | `model_01_baselines.py` | `modal_lag7` (1) | "tomorrow ≈ 7 days ago" |
| 1c | `rolling7d_mean` | `model_01_baselines.py` | `modal_roll7_mean` (1) | "tomorrow ≈ 7-day average" |
| 1d | `ridge_regression` | `model_01_baselines.py` | 38 numeric (std-scaled, median-imputed) | L2 — collinear lags would blow up OLS |
| 1e | `random_forest` | `model_01_baselines.py` | 38 numeric (median-imputed) | 60 trees, depth 16, leaf 25 (capped for speed) |
| 2 | **`gbm_lightgbm`** *(primary)* | `model_02_lightgbm.py` | **38 numeric + `apmc`** (39) | the main contender — see params below |
| 3 | `gbm_xgboost` | `model_05_xgboost.py` | 38 numeric + `apmc` (39, float32) | memory-optimised second booster |
| 4 | `spatial_gbm_lightgbm` *(GNN-lite)* | `model_04_spatial_gbm.py` | **41 numeric + `apmc`** (38 + 3 spatial) | LightGBM + nearest-mandi features |
| — | ~~`lstm`~~ *(retired)* | `model_03_lstm.py` | 7 raw vars × 30-day window | dropped: trees train faster and beat it; reference only |

**Key hyper-parameters**

- **LightGBM** — `objective="regression_l1"` (MAE-aligned, robust to price spikes),
  `n_estimators=4000`, `learning_rate=0.03`, `num_leaves=255`, `feature_fraction=0.8`,
  `bagging_fraction=0.8`, `min_child_samples=40`, **early stopping (120 rounds)** on the
  temporal validation slice.
- **XGBoost** — `objective="reg:absoluteerror"`, `tree_method="hist"`, `max_bin=256`,
  `max_depth=8`, `subsample=0.8`, `colsample_bytree=0.8`, `enable_categorical=True`,
  float32 matrices, early stopping (best iteration ≈ 3,700–3,950).
- **RandomForest** — 60 trees, `max_depth=16`, `min_samples_leaf=25` (capped for speed;
  accuracy is essentially unchanged for a baseline).
- **Ridge** — chosen over plain OLS because the price lags/rolling-means are highly
  collinear; `alpha=10` keeps coefficients from exploding on extreme test rows.

Each model also runs at **horizon = 3** (3 observed days ahead) so it lines up exactly
with the GNN's task. Metrics are tagged `@h1` / `@h3` in `results.csv` so both coexist.
Models are persisted to `artifacts/` (h=3 models carry an `_h3` suffix); the
recommendation layer uses **only** the next-day (h=1) LightGBM model.

---

## 7. Results

Test period = **all dates after 2022-12-31** — the same split the GNN benchmark uses.
Source of truth: [`artifacts/results.csv`](artifacts/results.csv) /
[`artifacts/results.txt`](artifacts/results.txt). Metrics: MAE & RMSE in ₹/quintal,
MAPE & sMAPE in %, R² → 1 is better.

### Horizon = 1 day (the project goal) · n = 115,132

| Rank | Model | MAE ₹/q | RMSE | MAPE % | sMAPE % | R² |
|---|-------|----:|-----:|----:|----:|----:|
| 🥇 | **gbm_lightgbm** | **50.44** | 190.17 | **2.40** | 2.27 | **0.9548** |
| 🥈 | spatial_gbm_lightgbm | 50.67 | 189.79 | 2.42 | 2.28 | 0.9549 |
| 🥉 | gbm_xgboost | 57.14 | 200.08 | 2.59 | 2.48 | 0.9499 |
| 4 | random_forest | 60.10 | 192.01 | 2.90 | 2.74 | 0.9539 |
| 5 | ridge_regression | 74.40 | 192.69 | 3.73 | 3.60 | 0.9536 |
| 6 | persistence_today | 75.23 | 202.01 | 3.50 | 3.36 | 0.9490 |
| 7 | rolling7d_mean | 221.58 | 418.86 | 10.03 | 9.57 | 0.7805 |
| 8 | seasonal_naive_7d | 408.49 | 710.87 | 18.50 | 17.49 | 0.3679 |

### Horizon = 3 days (matches the GNN) · n = 114,918

| Rank | Model | MAE ₹/q | RMSE | MAPE % | sMAPE % | R² |
|---|-------|----:|-----:|----:|----:|----:|
| 🥇 | **gbm_lightgbm** | **132.81** | 352.43 | **5.95** | 5.89 | **0.8447** |
| 🥈 | spatial_gbm_lightgbm | 133.66 | 354.11 | 5.98 | 5.92 | 0.8432 |
| 🥉 | gbm_xgboost | 141.24 | 363.82 | 6.18 | 6.21 | 0.8345 |
| 4 | random_forest | 150.86 | 353.26 | 7.15 | 6.83 | 0.8439 |
| 5 | ridge_regression | 183.46 | 360.12 | 9.07 | 8.65 | 0.8378 |
| 6 | persistence_today | 193.65 | 405.33 | 8.75 | 8.47 | 0.7945 |
| 7 | rolling7d_mean | 308.82 | 555.24 | 14.00 | 13.27 | 0.6145 |
| 8 | seasonal_naive_7d | 470.42 | 782.01 | 21.48 | 20.12 | 0.2353 |

### What the numbers say

- **`persistence_today` ("tomorrow ≈ today") is a deceptively strong bar** — MAE ₹75,
  MAPE 3.5%, R² 0.95 at h=1 — because mandi modal prices are highly autocorrelated day to
  day. This is exactly the baseline the original GNN **never reported against**, which is
  why "beating the GNN" alone is a weak claim. **Beating persistence is the real test** —
  and LightGBM does it decisively: **MAE ₹50.4 vs ₹75.2, a 33% error reduction**, with
  MAPE down from 3.5% → 2.4%.
- **LightGBM is the clear winner** at both horizons. XGBoost trails it slightly;
  RandomForest is a respectable mid-tier; Ridge essentially ties persistence.
- **The spatial "GNN-lite" features barely move the needle here** (50.67 vs 50.44 MAE) —
  within noise of plain LightGBM. The honest read: on this dataset the per-mandi price
  history already carries almost all the predictive signal, so the cross-mandi graph
  signal that a T-GCN spends its whole architecture on adds little. That is a *finding*,
  not a failure — it tells you the GNN's core premise is low-value here.
- The naïve seasonal/rolling baselines are poor, confirming the series is driven by
  recent level + momentum, not weekly seasonality.

---

## 8. Results vs the GNN benchmark

The benchmark notebook reports its T-GCN / StemGNN at **horizon = 3** on the
**7-day-smoothed** target (an *easier* task — see [§4](#4-methodology--and-the-one-thing-the-benchmark-got-wrong)).
Its setup, for the record:

- **Commodity:** onion · **107 mandi nodes** · features `[modal, max, min, t2m, d2m, tp, wind_speed]`.
- **Graph:** hybrid adjacency = `0.2 × distance + 0.8 × price-correlation`, 1,614 edges,
  mean degree 31.2.
- **Windowing:** 30-day lookback, 3-day horizon → Train 3,986 / Val 730 / Test 1,077
  graph snapshots.
- **Training:** Huber loss, Adam `lr=3e-4`, ≤40 epochs, early stopping (patience 5).
  T-GCN = 1,901 params; StemGNN = 31,129 params.

**Head-to-head at horizon = 3 (the GNN's own task):**

| Model | MAE ₹/q | RMSE | MAPE % | R² | Target |
|-------|----:|-----:|----:|----:|--------|
| **gbm_lightgbm (ours)** | **132.81** | **352.43** | **5.95** | **0.8447** | raw (harder) |
| spatial_gbm_lightgbm (ours) | 133.66 | 354.11 | 5.98 | 0.8432 | raw (harder) |
| gbm_xgboost (ours) | 141.24 | 363.82 | 6.18 | 0.8345 | raw (harder) |
| random_forest (ours) | 150.86 | 353.26 | 7.15 | 0.8439 | raw (harder) |
| _StemGNN (benchmark)_ | _322.04_ | _488.94_ | _14.45_ | _0.6590_ | 7-day smoothed (easier) |
| _T-GCN (benchmark)_ | _428.08_ | _606.85_ | _19.83_ | _0.4746_ | 7-day smoothed (easier) |

**Improvement of our LightGBM over the better GNN (StemGNN):**

| Metric | StemGNN | LightGBM | Improvement |
|--------|--------:|---------:|------------:|
| MAE | 322.04 | 132.81 | **−58.8%** |
| RMSE | 488.94 | 352.43 | **−27.9%** |
| MAPE | 14.45% | 5.95% | **−58.8%** |
| R² | 0.6590 | 0.8447 | **+0.186** |

> Even our **weakest tree model** (RandomForest, MAE 150.9) beats the **best GNN**
> (StemGNN, MAE 322.0) by more than 2×, while solving the strictly harder raw-target
> task. The takeaway: for this tabular price + weather + spatial problem,
> gradient-boosted trees dominate the heavyweight temporal GNNs on accuracy **and** are
> an order of magnitude cheaper, faster, and interpretable.

---

## 9. Feature importance

Both boosters export importances to `artifacts/`. **They use different importance
types**, which is why the rankings look different — read them together, not against each
other:

- **XGBoost → `gain`** ([`feat_importance_xgboost.csv`](artifacts/feat_importance_xgboost.csv)):
  how much each feature *reduces loss* when it splits — the "which features carry signal"
  view.
- **LightGBM → `split` count** ([`feat_importance_lightgbm.csv`](artifacts/feat_importance_lightgbm.csv)):
  how *often* a feature is used to split. High-cardinality features like `apmc` (107
  levels) naturally rack up many splits, so they top this list even when each split's
  gain is modest.

*(Both files come from the h=3 models — the last written in a full `run_all.py` — but the
ranking is representative of h=1 too.)*

### XGBoost — gain (signal carried), top 12

| Rank | Feature | Gain | Reading |
|---|---------|-----:|---------|
| 1 | `modal_price` | 0.279 | today's price — by far the strongest anchor |
| 2 | `min_price` | 0.093 | today's floor |
| 3 | `max_price` | 0.055 | today's ceiling |
| 4 | `modal_pct1` | 0.054 | 1-day % momentum |
| 5 | `modal_diff1` | 0.050 | 1-day absolute change |
| 6 | `modal_lag1` | 0.034 | yesterday's price |
| 7 | `modal_roll7_std` | 0.028 | recent volatility |
| 8 | `modal_roll30_mean` | 0.027 | monthly level |
| 9 | `apmc` | 0.025 | which mandi (level offset) |
| 10 | `month_sin` | 0.020 | seasonality |
| 11 | `month_cos` | 0.019 | seasonality |
| 12 | `modal_roll30_std` | 0.018 | monthly volatility |

### LightGBM — split count, top 10

| Rank | Feature | Splits |
|---|---------|-----:|
| 1 | `apmc` | 61,224 |
| 2 | `modal_roll30_std` | 28,687 |
| 3 | `modal_roll30_mean` | 25,508 |
| 4 | `doy_sin` | 22,150 |
| 5 | `modal_lag30` | 20,861 |
| 6 | `modal_lag14` | 20,743 |
| 7 | `modal_roll14_std` | 20,537 |
| 8 | `modal_price` | 19,734 |
| 9 | `modal_pct1` | 19,002 |
| 10 | `dayofyear` | 18,947 |

### Takeaways

- **Today's price level (`modal_price`, `min`, `max`) + short-term momentum
  (`modal_pct1`, `modal_diff1`, `modal_lag1`) dominate the signal** — this is *why*
  persistence is such a strong baseline, and why the models mostly learn small, smart
  corrections on top of "tomorrow ≈ today".
- **Volatility (`roll_std`) and monthly level (`roll30_mean`) matter** — the model
  widens/narrows its correction based on how choppy the mandi has been.
- **`apmc` (the mandi identity) is heavily used** — different markets sit at different
  price levels, and the model leans on that offset.
- **Weather (`t2m, d2m, tp, wind_speed`) and raw geo (`lat, lon`) rank low** — they
  refine but don't drive the next-day price. (Weather still earns its keep in the
  *recommendation* layer below, where it models spoilage risk, not price.)

---

## 10. The recommendation layer

[`scripts/recommend.py`](scripts/recommend.py) — the farmer-facing *"which mandi should I
sell to?"* overlay the brief asks for. For a farmer at `(lat, lon)`, every mandi is
scored by **net realisable price per quintal**:

```
net_price_per_quintal =  predicted_next_day_price          # trained LightGBM (h=1)
                       -  transport_cost(distance)          # haversine km × ₹/km/q
                       -  weather_risk_penalty              # heavy rain / extreme heat
```

- **price** → next-day prediction from the trained GBM (prefers LightGBM; falls back to a
  transparent rolling-7d heuristic if no model is saved yet).
- **distance** → vectorised haversine km from farmer → transport cost.
- **weather** → penalty for heavy rain (`tp > 15`) or extreme heat (`t2m > 38 °C`) at the
  destination mandi (spoilage / handling risk).

Every term is **explainable to a farmer** — a deliberately clear economic model, not a
black box. The constants (transport ₹/km, rain/heat thresholds and penalties) live at the
top of `recommend.py` and are tunable to local reality.

```bash
python scripts/recommend.py --lat 30.20 --lon 74.20 --topn 5 --max-distance 150 --quantity 10
```

Output ranks the top-N mandis with a full cost breakdown: `distance_km`, `pred_price`,
`transport_cost`, `weather_penalty`, `weather_note`, `net_price_per_quintal`,
`net_total`.

---

## 11. Reproducing the results

The committed repo contains **code + the benchmark notebook + the small result files**.
The large inputs and outputs are git-ignored and rebuilt locally:

1. **Get the data.** Place the three CSVs in `data/`:
   ```
   data/final_modal_price.csv
   data/final_max_price.csv
   data/final_min_price.csv
   ```
   (Schema: `date, apmc, <price>, lat, lon, t2m, d2m, tp, wind_speed`. They are
   git-ignored due to size — distribute them alongside the paper, e.g. as a release asset
   or dataset link.)

2. **Install deps.** `pip install -r requirements.txt`

3. **Train + evaluate.** `python scripts/run_all.py`
   This regenerates every `artifacts/*.joblib` model and overwrites
   `artifacts/results.csv` / `results.txt` with the numbers in this README.

4. **(Optional) recommend.** `python scripts/recommend.py --lat 30.2 --lon 74.2`
   (needs the trained next-day LightGBM from step 3).

Determinism: every model fixes `random_state=42`; the split is purely date-based, so
results are reproducible run-to-run (minor float jitter aside).

---

## 12. Artifacts inventory

Everything in [`artifacts/`](artifacts/):

| File | Committed? | What it is |
|------|:---:|-----------|
| `results.csv` | ✅ | machine-readable metrics, one row per `model@hN` |
| `results.txt` | ✅ | human-readable leaderboard, grouped by horizon, with the GNN benchmark |
| `full_run.log` | ✅ | verbose timestamped training log of the reference run (~26 min) |
| `feat_importance_lightgbm.csv` | ✅ | LightGBM split-count importances |
| `feat_importance_xgboost.csv` | ✅ | XGBoost gain importances |
| `model_gbm_lightgbm.joblib` | ⛔ ignored | **next-day** LightGBM (used by `recommend.py`) |
| `model_gbm_lightgbm_h3.joblib` | ⛔ ignored | 3-day LightGBM |
| `model_gbm_xgboost{,_h3}.joblib` | ⛔ ignored | next-day / 3-day XGBoost |
| `model_spatial_gbm_lightgbm{,_h3}.joblib` | ⛔ ignored | next-day / 3-day spatial GBM |
| `model_lstm.pt` | ⛔ ignored | retired LSTM checkpoint (reference only) |
| `*_sm7.joblib` | ⛔ ignored | **legacy** — from an earlier *smoothed-target* experiment, superseded by the raw-target pipeline. Safe to delete. |

Each `.joblib` bundles `{model, feats, cat, backend, horizon}` so it can be loaded and
used for prediction without re-deriving the feature list.

---

## 13. Roadmap

- **Multi-horizon forecasts (2–7 days)** so farmers can *time* the sale, not just react.
- **Quantile / interval predictions** (LightGBM quantile loss) for risk-aware advice
  ("price is likely ₹X, but could dip to ₹Y").
- **A true temporal GNN** — only if it can be shown to clearly beat the GNN-lite tabular
  model (so far the spatial signal looks low-value here).
- **A small map UI** overlaying predicted prices + the recommended mandi for a farmer's
  location.

---

### Success criteria — status

| Criterion | Status |
|-----------|--------|
| Beat `persistence_today` on MAE/MAPE | ✅ LightGBM ₹50.4 vs ₹75.2 (−33% MAE) @ h=1 |
| Beat the benchmark GNN on MAPE / R² | ✅ −58.8% MAPE, +0.186 R² vs StemGNN @ h=3 |
| Deliver the "which mandi?" recommendation layer | ✅ `scripts/recommend.py` |
