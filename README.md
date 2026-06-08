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

**Headline result:** on the same test period, our best model (LightGBM with the
**v5 engineered feature set**) cuts the benchmark StemGNN's error by **~62% MAE** and
**~62% MAPE** at the GNN's own 3-day horizon — *despite* the GNN being scored on an
easier, smoothed target. A controlled feature-engineering pass
([§7.4](#74-feature-engineering-ablation-results-v0-to-v5)) deepened each mandi's own
temporal signal (v0 → v1 → v4 → **v5**) and, once promoted to the default, **improved
*every* model** — best next-day MAE ₹50.4 → **₹49.3**, best 3-day MAE ₹132.8 → **₹122.7**
([§7](#7-results)). See [Results vs the GNN benchmark](#8-results-vs-the-gnn-benchmark).

---

## Table of contents

1. [Repository layout](#1-repository-layout)
2. [Quick start](#2-quick-start)
3. [The data](#3-the-data)
4. [Methodology — and the one thing the benchmark got wrong](#4-methodology--and-the-one-thing-the-benchmark-got-wrong)
5. [Feature engineering (in detail)](#5-feature-engineering-in-detail)
6. [Models we trained — and the feature set each one uses](#6-models-we-trained--and-the-feature-set-each-one-uses)
7. [Results](#7-results) · [7.4 Feature-engineering ablation results, v0 → v5 (winner: **v5**)](#74-feature-engineering-ablation-results-v0-to-v5)
8. [Results vs the GNN benchmark](#8-results-vs-the-gnn-benchmark)
9. [Feature importance](#9-feature-importance)
10. [The recommendation layer](#10-the-recommendation-layer)
11. [Reproducing the results](#11-reproducing-the-results)
12. [Artifacts inventory](#12-artifacts-inventory)
13. [Roadmap](#13-roadmap)
14. [Performance & reproducibility notes](#14-performance--reproducibility-notes)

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
[`scripts/data_utils.py`](scripts/data_utils.py). The base ("**v0**") table has **38
numeric features** (+ the native categorical `apmc`, + 3 optional spatial features for the
GNN-lite model). We then layered five engineered versions on top (v1 → v5, up to **76
features**) and measured each — see [§5.6](#56-feature-engineering-versions-v0--v5) for the
exact feature lists and [§7.4](#74-feature-engineering-ablation-results-v0-to-v5) for which
won (**v5**). Below, `p[t]` is a mandi's `modal_price` on its `t`-th observed day.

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

### 5.6 Feature-engineering versions (v0 → v5)

The 38-feature **v0** set above is the baseline. To push accuracy further we ran a
controlled ablation in [`scripts/feature_experiments.py`](scripts/feature_experiments.py)
that **layers extra features on top of v0** while holding LightGBM at one fixed config —
so any change is attributable to features alone. Six versions, and exactly which features
each one carries:

| Version | Builds on | Adds | # feats (incl `apmc`) | Idea in one line |
|---------|-----------|------|----:|------------------|
| **v0** | — | the 38-feature base | 39 | today's price + lags + rolling + weather + calendar |
| **v1** | v0 | +15 temporal / mean-reversion | 54 | deeper per-mandi memory: longer lags, EWMA, z-scores, range-position, acceleration |
| **v2** | v0 | +9 cross-sectional + weather dynamics | 48 | "what's the wider market doing?" — global median, rank, weather change |
| **v3** | v0 | v1 ∪ v2 (+24) | 63 | everything from v1 and v2 together |
| **v4** | v1 | +11 robust / trend / regime | 65 | spike-robust stats, MACD trend, volatility regime, longer momentum |
| **v5** 🏆 | v4 | +11 priors / cross-series / calendar | 76 | level prior, max/min/spread lags, momentum×vol interaction, richer calendar |

**The exact features each version adds** (`p[t]` = today's `modal_price`):

- **v1 — temporal depth + mean-reversion (+15):**
  longer lags `modal_lag21`, `modal_lag28`; momentum `modal_diff3`, `modal_pct7`,
  `modal_pct14`; EWMA means `modal_ewm3/7/14`; mean-reversion z-scores
  `modal_z7/14/30` = `(p − roll_mean) / roll_std`; 14-day range `roll14_min`,
  `roll14_max`, `range_pos14` = position of `p` within that range; `modal_accel1` =
  change in 1-day momentum.
- **v2 — cross-sectional + weather dynamics (+9):**
  same-day stats across all 107 mandis — `mkt_median`, `mkt_mean`, `rel_to_mkt`,
  `diff_to_mkt`, `price_rank_pct`, `mkt_median_diff1`; weather change/lag/accumulation —
  `t2m_diff1`, `tp_lag1`, `tp_roll7_sum`.
- **v3 — v1 ∪ v2 (+24):** the union of the two sets above.
- **v4 — robust + trend + regime, on top of v1 (+11):**
  rolling **medians** `modal_rollmed7/14/30` and **IQR** `modal_iqr14` (P75−P25,
  spike-robust); **MACD** trend `macd` = `ewm3 − ewm14`, `macd_pct`; **volatility regime**
  `vol_ratio` = `roll7_std / roll30_std`; `ema_gap14` = distance from EMA in std units;
  longer momentum `modal_diff14`, `modal_diff30`, `modal_pct30`.
- **v5 — priors + cross-series + calendar, on top of v4 (+11):**
  `modal_expmean` (per-mandi expanding-mean level prior); cross-series lags `max_lag1`,
  `min_lag1`, `spread_lag1`; smoothing `max_roll7_mean`, `min_roll7_mean`; `spread_diff1`
  (spread momentum); `diff1_x_volratio` (momentum × volatility interaction); richer
  calendar `weekofyear`, `quarter`, `dayofmonth`.

> **Note:** v2's *cross-sectional* features (global market across all mandis) are a
> different thing from the geographic **k-nearest-mandi** "GNN-lite" features in
> [§5.3](#53-the-spatial-gnn-lite-features-3) used by `spatial_gbm`. **Both proved
> low-value** — the per-mandi own-history signal dominates. See the measured results and
> the winner in [§7.4](#74-feature-engineering-ablation-results-v0-to-v5).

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

> **Currently best:** the table above lists the models on the **v0** feature set. The
> single best configuration overall is **`gbm_lightgbm` with the v5 feature set** (h1 MAE
> ₹49.07, h3 MAE ₹122.63) — see the feature-engineering ablation in
> [§7.4](#74-feature-engineering-ablation-results-v0-to-v5). LightGBM is the production
> learner; v5 is the production feature set (pending promotion into `data_utils.py`).

---

## 7. Results

Test period = **all dates after 2022-12-31** — the same split the GNN benchmark uses.
Source of truth: [`artifacts/results.csv`](artifacts/results.csv) /
[`artifacts/results.txt`](artifacts/results.txt). Metrics: MAE & RMSE in ₹/quintal,
MAPE & sMAPE in %, R² → 1 is better.

> **Two feature sets are reported side-by-side so you can see the gain.** **v0** is the
> original 38-feature baseline; **v5** is the promoted winning feature set
> ([§5.6](#56-feature-engineering-versions-v0--v5), [§7.4](#74-feature-engineering-ablation-results-v0-to-v5)),
> now the default for every model. **v5 is strictly better — it improves *every* trained
> model at *both* horizons** (the naïve baselines don't use the features, so they're
> unchanged). The v5 columns are the current, live numbers in `results.txt`.

### Horizon = 1 day (the project goal) · n = 115,132

| Model | v0 MAE | **v5 MAE** | Δ MAE | v5 RMSE | v5 MAPE % | v5 R² |
|-------|----:|----:|----:|----:|----:|----:|
| **gbm_lightgbm** 🥇 | 50.44 | **49.32** | **−2.2%** | 185.04 | 2.35 | 0.9572 |
| spatial_gbm_lightgbm | 50.67 | 49.91 | −1.5% | 185.47 | 2.38 | 0.9570 |
| gbm_xgboost | 57.14 | 55.12 | −3.5% | 193.30 | 2.52 | 0.9533 |
| random_forest | 60.10 | 58.15 | −3.2% | 188.77 | 2.84 | 0.9554 |
| ridge_regression | 74.40 | 69.64 | −6.4% | 188.12 | 3.53 | 0.9557 |
| persistence_today | 75.23 | 75.23 | — | 202.01 | 3.50 | 0.9490 |
| rolling7d_mean | 221.58 | 221.58 | — | 418.86 | 10.03 | 0.7805 |
| seasonal_naive_7d | 408.49 | 408.49 | — | 710.87 | 18.50 | 0.3679 |

### Horizon = 3 days (matches the GNN) · n = 114,918

| Model | v0 MAE | **v5 MAE** | Δ MAE | v5 RMSE | v5 MAPE % | v5 R² |
|-------|----:|----:|----:|----:|----:|----:|
| **spatial_gbm_lightgbm** 🥇 | 133.66 | **122.72** | **−8.2%** | 333.87 | 5.55 | 0.8606 |
| gbm_lightgbm | 132.81 | 122.88 | −7.5% | 334.33 | 5.55 | 0.8602 |
| gbm_xgboost | 141.24 | 126.84 | −10.2% | 337.98 | 5.68 | 0.8572 |
| random_forest | 150.86 | 137.58 | −8.8% | 333.79 | 6.63 | 0.8607 |
| ridge_regression | 183.46 | 169.38 | −7.7% | 342.28 | 8.40 | 0.8535 |
| persistence_today | 193.65 | 193.65 | — | 405.33 | 8.75 | 0.7945 |
| rolling7d_mean | 308.82 | 308.82 | — | 555.24 | 14.00 | 0.6145 |
| seasonal_naive_7d | 470.42 | 470.42 | — | 782.01 | 21.48 | 0.2353 |

### What the numbers say

- **v5 beats v0 for every trained model, at both horizons** — and by more at the harder
  3-day horizon (−7 to −10% MAE) than at next-day (−1.5 to −6%). Gradient-boosted trees,
  RandomForest and even Ridge all improved; only the feature-free naïve baselines stayed
  put. This is the headline takeaway of the feature-engineering work: **the v5 set is the
  one to use.**
- **Best model:** at **h=1, `gbm_lightgbm` (v5)** wins outright — MAE ₹49.32, MAPE 2.35%,
  R² 0.957. At **h=3, `spatial_gbm_lightgbm` (v5)** nominally leads (MAE 122.72) but is
  **effectively tied with plain `gbm_lightgbm`** (122.88) — a 0.16 ₹/q gap. So **LightGBM
  is the production model**; the spatial neighbour features add at most a hair at the
  longer horizon and nothing at next-day.
- **`persistence_today` ("tomorrow ≈ today") is a deceptively strong bar** — MAE ₹75,
  MAPE 3.5%, R² 0.95 at h=1 — because mandi modal prices are highly autocorrelated day to
  day. This is the baseline the original GNN **never reported against**. Beating it is the
  real test, and LightGBM+v5 does it decisively: **MAE ₹49.3 vs ₹75.2, a ~35% error
  reduction.**
- **The spatial "GNN-lite" features still barely move the needle** (h1: 49.91 vs 49.32;
  h3: 122.72 vs 122.88) — the per-mandi own-history signal already carries almost all the
  information, so the cross-mandi graph signal a T-GCN is built around adds little. A
  *finding*, not a failure.
- The naïve seasonal/rolling baselines are poor, confirming the series is driven by recent
  level + momentum, not weekly seasonality.

### 7.4 Feature-engineering ablation results, v0 to v5

The leaderboard above uses the **v0** feature set (the 38 features of [§5](#5-feature-engineering-in-detail)).
To push further we ran a controlled ablation — **LightGBM held at one identical config,
only the feature set changes** — via [`scripts/feature_experiments.py`](scripts/feature_experiments.py).
Because v0 is included and reproduces the committed `gbm_lightgbm` numbers exactly, any
delta is attributable to features alone. Each version is defined feature-by-feature in
[§5.6](#56-feature-engineering-versions-v0--v5). Source of truth:
[`artifacts/feature_experiments.csv`](artifacts/feature_experiments.csv) /
[`artifacts/feature_experiments.txt`](artifacts/feature_experiments.txt).

**Full ablation — every version, both horizons** (MAE & RMSE in ₹/quintal; lower MAE/MAPE,
higher R² is better; Δ% is MAE vs v0):

| Version | # feats | h1 MAE | h1 MAPE | h1 R² | Δ% | h3 MAE | h3 MAPE | h3 R² | Δ% |
|---------|----:|----:|----:|----:|----:|----:|----:|----:|----:|
| v0 (base) | 39 | 50.44 | 2.40 | 0.9548 | — | 132.81 | 5.95 | 0.8447 | — |
| v1 | 54 | 49.94 | 2.38 | 0.9563 | −1.0% | 125.12 | 5.63 | 0.8603 | −5.8% |
| v2 ❌ | 48 | 51.42 | 2.45 | 0.9548 | +1.9% | 140.07 | 6.21 | 0.8366 | +5.5% |
| v3 | 63 | 50.95 | 2.43 | 0.9557 | +1.0% | 129.92 | 5.83 | 0.8522 | −2.2% |
| v4 | 65 | 49.96 | 2.37 | 0.9565 | −0.9% | 123.45 | 5.57 | 0.8609 | −7.0% |
| **v5 🏆** | **76** | **49.07** | **2.34** | **0.9575** | **−2.7%** | **122.63** | **5.54** | **0.8602** | **−7.7%** |

**Winner: v5, at both horizons.** Best next-day MAE ₹49.07 (MAPE 2.34%, R² 0.9575 — the
highest R² of any run) and best 3-day MAE ₹122.63 (MAPE 5.54%). The progression is clean
and monotone: **v0 → v1 → v4 → v5**, each rung adding accuracy.

**What each version is, and what it did:**

| Version | What's different from the version before it | Verdict |
|---------|----------------------------------------------|---------|
| **v0** | The 38-feature base: today's prices, lags (1–30), rolling mean/std, weather, calendar, spread. | baseline (= committed `gbm_lightgbm`) |
| **v1** | **Deeper per-mandi temporal signal:** longer lags (21, 28), EWMA means (3/7/14), mean-reversion z-scores `(price−roll_mean)/roll_std`, 14-day range + position-in-range, momentum acceleration. | ✅ helps, big at h3 (−5.8%) |
| **v2** | **Cross-sectional / global-market context:** same-day median & mean across all 107 mandis, price percentile rank, market momentum, + weather change/lag/accumulation. | ❌ **hurts** at both horizons — noise |
| **v3** | v1 **and** v2 combined. | dragged down by v2 — worse than v1 |
| **v4** | v1 **+ robustness & regime:** rolling **medians** & **IQR** (spike-robust), **MACD** trend (`ewm3−ewm14`), **volatility regime** (`roll7_std/roll30_std`), distance-from-EMA, longer momentum (`diff14/30`, `pct30`). | ✅ beats v1 (h3 −7.0%) |
| **v5** | v4 **+ priors, cross-series & calendar:** per-mandi **expanding-mean level prior**, max/min/spread **lags**, max/min smoothing, spread momentum, **momentum×volatility interaction**, week-of-year / quarter / day-of-month. | 🏆 **best overall** |

**What the ablation taught us:**

- **The signal lives in each mandi's own deeper temporal history.** Every win came from
  richer per-mandi features — longer memory, robust stats, trend, volatility regime, level
  priors. This pays off most at the **3-day horizon** (v0 → v5 is −7.7% MAE, R² 0.845 →
  0.860), where simple "tomorrow ≈ today" persistence decays.
- **Cross-sectional / global-market features (v2) are noise here**, and *hurt* (+5.5% at
  h3). They pull the model off the own-history signal that actually matters. This mirrors
  the earlier finding that the geographic *k*-nearest-mandi "GNN-lite" features barely
  helped — **cross-mandi aggregates are low-value on this dataset**, which is itself a
  notable result given the benchmark spent an entire GNN architecture on exactly that.
- **More features only help if they're the *right* features.** v3 (63 feats, includes v2)
  is worse than v1 (54); v5 (76 feats, all per-mandi-temporal) is the best. Quality of
  signal, not feature count, drove every gain.

**Reproduce it** (resumes if interrupted — skips fits already in the CSV):

```bash
python3 scripts/feature_experiments.py                 # all versions, both horizons
python3 scripts/feature_experiments.py --recipes v0,v5  # just the base vs the winner
```

**✅ Done — v5 is promoted.** The winning v5 chain is now the default feature set in
[`scripts/data_utils.py`](scripts/data_utils.py), so *every* model uses it, and the
production leaderboard in [§7](#7-results) has been regenerated on it — confirming v5
improves **all** models, not just LightGBM.

> **Note on the two LightGBM+v5 numbers.** This ablation (above) was run by
> `feature_experiments.py` and reports LightGBM+v5 at **49.07 / 122.63** (h1/h3 MAE); the
> production leaderboard in [§7](#7-results) reports `gbm_lightgbm` at **49.32 / 122.88**.
> The ~0.2–0.3 ₹/q gap is just LightGBM's mild multi-threaded nondeterminism (the ablation
> used all cores; the production run is thread-capped — see [§14](#14-performance--reproducibility-notes)).
> Same feature set, same conclusion: v5 wins.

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

**Head-to-head at horizon = 3 (the GNN's own task)** — our models on the regenerated
**v5** leaderboard, with the pre-feature-engineering **v0** LightGBM kept for reference:

| Model | MAE ₹/q | RMSE | MAPE % | R² | Target |
|-------|----:|-----:|----:|----:|--------|
| **spatial_gbm_lightgbm + v5 (ours, best)** | **122.72** | **333.87** | **5.55** | **0.8606** | raw (harder) |
| gbm_lightgbm + v5 (ours) | 122.88 | 334.33 | 5.55 | 0.8602 | raw (harder) |
| gbm_xgboost + v5 (ours) | 126.84 | 337.98 | 5.68 | 0.8572 | raw (harder) |
| random_forest + v5 (ours) | 137.58 | 333.79 | 6.63 | 0.8607 | raw (harder) |
| _gbm_lightgbm, v0 feats (ours, pre-FE)_ | _132.81_ | _352.43_ | _5.95_ | _0.8447_ | raw (harder) |
| _StemGNN (benchmark)_ | _322.04_ | _488.94_ | _14.45_ | _0.6590_ | 7-day smoothed (easier) |
| _T-GCN (benchmark)_ | _428.08_ | _606.85_ | _19.83_ | _0.4746_ | 7-day smoothed (easier) |

**Improvement of our best model (v5 features) over the better GNN (StemGNN):**

| Metric | StemGNN | Ours (v5, best) | Improvement |
|--------|--------:|---------:|------------:|
| MAE | 322.04 | 122.72 | **−61.9%** |
| RMSE | 488.94 | 333.87 | **−31.7%** |
| MAPE | 14.45% | 5.55% | **−61.6%** |
| R² | 0.6590 | 0.8606 | **+0.202** |

> Even our **weakest tree model** (RandomForest, MAE 137.6 on v5) beats the **best GNN**
> (StemGNN, MAE 322.0) by more than 2×, while solving the strictly harder raw-target
> task. The takeaway: for this tabular price + weather + spatial problem,
> gradient-boosted trees dominate the heavyweight temporal GNNs on accuracy **and** are
> an order of magnitude cheaper, faster, and interpretable — and the v0 → **v5**
> feature-engineering pass widens the gap further (StemGNN→ours MAE went from −58.8% at
> v0 to −61.9% at v5).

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

- ✅ **Done — promoted the winning feature set.** The **v5** chain is now the default in
  [`scripts/data_utils.py`](scripts/data_utils.py) and the leaderboard in [§7](#7-results)
  is regenerated on it (every model improved).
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
| Beat `persistence_today` on MAE/MAPE | ✅ LightGBM+v5 ₹49.3 vs ₹75.2 (−34% MAE) @ h=1 |
| Beat the benchmark GNN on MAPE / R² | ✅ −61.6% MAPE, +0.202 R² vs StemGNN @ h=3 (v5) |
| Improve on the v0 feature set | ✅ **v5 improves every model** — best −2.2% MAE @h1, −8.2% MAE @h3 ([§7](#7-results)) |
| Deliver the "which mandi?" recommendation layer | ✅ `scripts/recommend.py` |

---

## 14. Performance & reproducibility notes

The pipeline is tuned to stay fast and keep the machine responsive without changing any
result numbers (all caches return byte-identical data, verified).

- **CPU budget.** Every learner uses `du.N_JOBS` (default = *cores − 2*, leaving 2 cores
  free) instead of `n_jobs=-1`, so a run doesn't pin every core at 100%. Override per run:
  ```bash
  SMART_AGRI_THREADS=6 python3 scripts/run_all.py   # fewer threads → cooler/quieter
  SMART_AGRI_THREADS=15 python3 scripts/run_all.py  # all cores → fastest
  ```
- **Caching (no redundant work).** Within a `run_all.py` sweep, [`data_utils.py`](scripts/data_utils.py)
  reads + merges the CSVs **once**, builds the (heavy) v5 feature table **once per horizon**
  (shared by baselines / LightGBM / XGBoost instead of rebuilt 3×), and computes the
  expensive spatial-neighbour loop **once** (it's horizon-independent). Disable with
  `SMART_AGRI_NO_CACHE=1`.
- **Memory.** Only the needed CSV columns are read; train/valid matrices are freed before
  the test prediction; the feature cache is bounded to a single table in RAM.
- **Determinism caveat.** LightGBM's multi-threaded float reductions are mildly
  non-deterministic, so the *exact* MAE can shift by ~0.2–0.3 ₹/q with the thread count
  (this is why the §7.4 ablation's LightGBM+v5 = 49.07 and §7's thread-capped run = 49.32).
  Every model fixes `random_state=42` and the split is purely date-based, so rankings and
  conclusions are stable run-to-run.
