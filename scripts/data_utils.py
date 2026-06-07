"""
data_utils.py
-------------
Shared data loading, feature engineering, time-split, evaluation and geo
helpers for the mandi next-day price-prediction experiments.

REAL dataset = three CSVs that share an identical key + weather schema:

    final_modal_price.csv :  date, apmc, modal_price, lat, lon, t2m, d2m, tp, wind_speed
    final_max_price.csv   :  date, apmc, max_price,   lat, lon, t2m, d2m, tp, wind_speed
    final_min_price.csv   :  date, apmc, min_price,   lat, lon, t2m, d2m, tp, wind_speed

  apmc       = mandi / market name (Punjab APMCs)
  lat, lon   = mandi location
  t2m        = 2 m air temperature
  d2m        = 2 m dew-point temperature
  tp         = total precipitation
  wind_speed = wind speed

We merge the three on (date, apmc), build per-mandi time-series features, and
predict the NEXT-DAY modal price.

To keep the comparison with the GNN notebook fair we reuse its temporal split:
    train  <= 2020-12-31
    valid  <= 2022-12-31
    test   >  2022-12-31
"""

from __future__ import annotations

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd

# numpy 2.x on Apple-Silicon BLAS emits spurious divide/overflow/invalid
# RuntimeWarnings from `matmul` even when results are correct. Silence the
# matmul ones globally so every experiment script has clean output.
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*matmul.*")


# --------------------------------------------------------------------------- #
# Progress bar helper (tqdm if available, transparent fallback otherwise)
# --------------------------------------------------------------------------- #
def pbar(iterable, desc="", total=None):
    """Wrap an iterable in a tqdm progress bar; no-op if tqdm is missing."""
    try:
        from tqdm.auto import tqdm
        return tqdm(iterable, desc=desc, total=total, leave=True)
    except Exception:
        return iterable


# --------------------------------------------------------------------------- #
# Real-time progress logging with elapsed timing
# --------------------------------------------------------------------------- #
_T0 = time.time()        # process start, for absolute elapsed time


def _fmt(sec: float) -> str:
    """Human-friendly duration: 1.2s / 1m05s / 1h02m."""
    sec = float(sec)
    if sec < 60:
        return f"{sec:.1f}s"
    if sec < 3600:
        return f"{int(sec // 60)}m{int(sec % 60):02d}s"
    return f"{int(sec // 3600)}h{int((sec % 3600) // 60):02d}m"


def log(msg: str):
    """Timestamped progress line: [+elapsed] message (flushed immediately)."""
    print(f"[+{_fmt(time.time() - _T0):>6}] {msg}", flush=True)


class step:
    """Context manager that logs start/end of a stage with its duration.

    Usage:
        with du.step("Loading CSVs"):
            df = du.load_merged()
        # -> "[+  0.0s] ▶ Loading CSVs ..."
        # -> "[+ 12.3s] ✓ Loading CSVs (12.3s)"
    """

    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        self.t = time.time()
        log(f"▶ {self.name} ...")
        return self

    def __exit__(self, exc_type, exc, tb):
        dur = time.time() - self.t
        if exc_type is None:
            log(f"✓ {self.name} ({_fmt(dur)})")
        else:
            log(f"✗ {self.name} FAILED after {_fmt(dur)}: {exc}")
        return False   # never suppress exceptions

# --------------------------------------------------------------------------- #
# Paths & config
# --------------------------------------------------------------------------- #
# This file lives in <project>/scripts/, so the project root is one level up.
# The CSVs live in <project>/data/ and all outputs go to <project>/artifacts/.
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODAL_CSV = os.path.join(DATA_DIR, "final_modal_price.csv")
MAX_CSV = os.path.join(DATA_DIR, "final_max_price.csv")
MIN_CSV = os.path.join(DATA_DIR, "final_min_price.csv")
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

# Same split boundaries the GNN notebook used (fair comparison).
TRAIN_END = "2020-12-31"
VAL_END = "2022-12-31"

HORIZON = 1                      # predict the next observed day (goal = next day)
MAX_TARGET_GAP_DAYS = 7         # drop targets further than this into the future

# NOTE: We deliberately predict the RAW next-day price. We do NOT smooth the
# target series (the GNN notebook did, which makes the answer a 7-day average
# overlapping the inputs -> inflated, misleading metrics). Trend information is
# still available to models via leak-free rolling-mean FEATURES (modal_roll7_mean
# etc.) added in add_series_features — smoothing as an input is fine; smoothing
# the target is not.

SERIES_KEY = "apmc"
WEATHER_COLS = ["t2m", "d2m", "tp", "wind_speed"]
PRICE_COLS = ["modal_price", "max_price", "min_price"]
GEO_COLS = ["lat", "lon"]
TARGET = "target_next_modal"


# --------------------------------------------------------------------------- #
# Loading / merging
# --------------------------------------------------------------------------- #
def load_merged(nrows: int | None = None, verbose: bool = True) -> pd.DataFrame:
    """Merge the three price CSVs on (date, apmc), keep weather + geo once."""
    keep_weather = GEO_COLS + WEATHER_COLS
    if verbose:
        log("  reading final_modal_price.csv ...")
    modal = pd.read_csv(MODAL_CSV, parse_dates=["date"], nrows=nrows)
    if verbose:
        log(f"    modal rows={len(modal):,}; reading max + min ...")
    maxp = pd.read_csv(MAX_CSV, parse_dates=["date"], nrows=nrows,
                       usecols=["date", "apmc", "max_price"])
    minp = pd.read_csv(MIN_CSV, parse_dates=["date"], nrows=nrows,
                       usecols=["date", "apmc", "min_price"])
    if verbose:
        log("    merging modal+max+min on (date, apmc) ...")
    df = (modal[["date", "apmc", "modal_price"] + keep_weather]
          .merge(maxp, on=["date", "apmc"], how="inner")
          .merge(minp, on=["date", "apmc"], how="inner"))
    df = df.sort_values(["apmc", "date"]).reset_index(drop=True)
    if verbose:
        log(f"    merged rows={len(df):,}  mandis={df['apmc'].nunique()}  "
            f"dates {df['date'].min().date()}..{df['date'].max().date()}")
    return df


# --------------------------------------------------------------------------- #
# Target + feature engineering
# --------------------------------------------------------------------------- #
def add_target(df: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Modal price `horizon` observed-rows ahead, per mandi (gap-filtered).

    horizon=1 -> next observed day (the project goal).
    horizon=3 -> 3 observed days ahead (matches the GNN notebook's horizon=3,
                 so the two approaches can be compared on the same task).
    """
    g = df.groupby(SERIES_KEY, sort=False)
    df[TARGET] = g["modal_price"].shift(-horizon)
    next_date = g["date"].shift(-horizon)
    df["target_gap_days"] = (next_date - df["date"]).dt.days
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df["date"]
    df["dayofweek"] = d.dt.dayofweek
    df["month"] = d.dt.month
    df["dayofyear"] = d.dt.dayofyear
    df["is_weekend"] = (d.dt.dayofweek >= 5).astype(int)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)
    df["doy_sin"] = np.sin(2 * np.pi * df["dayofyear"] / 365.0)
    df["doy_cos"] = np.cos(2 * np.pi * df["dayofyear"] / 365.0)
    return df


def add_series_features(df: pd.DataFrame,
                        lags=(1, 2, 3, 7, 14, 30)) -> pd.DataFrame:
    """Per-mandi lags, differences, rolling stats, and spread features.

    All computed within each apmc group and only from PAST values, so there is
    no leakage of the prediction-day target.
    """
    g = df.groupby(SERIES_KEY, sort=False)
    for L in lags:
        df[f"modal_lag{L}"] = g["modal_price"].shift(L)
    df["modal_diff1"] = df["modal_price"] - df["modal_lag1"]
    df["modal_diff7"] = df["modal_price"] - df["modal_lag7"]
    df["modal_pct1"] = df["modal_diff1"] / df["modal_lag1"].replace(0, np.nan)

    # rolling stats on price (min_periods keeps early rows usable)
    for w in (7, 14, 30):
        df[f"modal_roll{w}_mean"] = g["modal_price"].transform(
            lambda s: s.rolling(w, min_periods=1).mean())
        df[f"modal_roll{w}_std"] = g["modal_price"].transform(
            lambda s: s.rolling(w, min_periods=2).std())
    # intraday spread (max-min) — a volatility signal already in the data
    df["price_spread"] = df["max_price"] - df["min_price"]
    df["spread_pct"] = df["price_spread"] / df["modal_price"].replace(0, np.nan)
    # weather rolling (3-day) to smooth noise
    for c in WEATHER_COLS:
        df[f"{c}_roll3"] = g[c].transform(
            lambda s: s.rolling(3, min_periods=1).mean())
    return df


def build_features(df: pd.DataFrame, horizon: int = HORIZON,
                   verbose: bool = True) -> pd.DataFrame:
    """Build the modelling table. The target is the RAW next-day modal price
    (we never smooth the target — see the note next to TARGET).
    """
    n0 = len(df)
    if verbose:
        log(f"  feature build on {n0:,} rows (horizon={horizon}, raw target) ...")
        log("    [1/4] target + gap ...")
    df = add_target(df, horizon=horizon)
    if verbose:
        log("    [2/4] calendar features ...")
    df = add_calendar_features(df)
    if verbose:
        log("    [3/4] per-mandi lags / rolling / spread / weather ...")
    df = add_series_features(df)
    # Replace +/-inf produced by ratio features (e.g. pct-change divided by a
    # zero lag price) with NaN so downstream imputation handles them instead of
    # feeding inf into model matmuls.
    df = df.replace([np.inf, -np.inf], np.nan)
    if verbose:
        log("    [4/4] dropping rows without a usable target ...")
    # Rows with a usable, near-term target. The acceptable calendar gap scales
    # with horizon (a 3-step-ahead target spans more days than a 1-step one).
    max_gap = MAX_TARGET_GAP_DAYS * horizon
    mask = df[TARGET].notna() & (df["target_gap_days"].between(1, max_gap))
    out = df[mask].reset_index(drop=True)
    if verbose:
        log(f"    kept {len(out):,}/{n0:,} rows ({len(out)/max(n0,1):.0%})")
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    # NOTE: `target_gap_days` is deliberately EXCLUDED — it is derived from the
    # future target date, so using it as a feature would leak information about
    # the prediction horizon. It is only used internally to filter rows.
    base = (PRICE_COLS + GEO_COLS + WEATHER_COLS +
            ["dayofweek", "month", "dayofyear", "is_weekend",
             "month_sin", "month_cos", "doy_sin", "doy_cos",
             "modal_diff1", "modal_diff7", "modal_pct1",
             "price_spread", "spread_pct"])
    base += [c for c in df.columns if c.startswith("modal_lag")
             or c.startswith("modal_roll")
             or c.endswith("_roll3")]
    feats = [c for c in base if c in df.columns and c != TARGET]
    seen, out = set(), []
    for c in feats:
        if c not in seen:
            seen.add(c); out.append(c)
    return out


# --------------------------------------------------------------------------- #
# Time-based split (matches the GNN notebook boundaries)
# --------------------------------------------------------------------------- #
def time_split(df: pd.DataFrame,
               train_end: str = TRAIN_END, val_end: str = VAL_END):
    te = pd.Timestamp(train_end)
    ve = pd.Timestamp(val_end)
    train = df[df["date"] <= te]
    valid = df[(df["date"] > te) & (df["date"] <= ve)]
    test = df[df["date"] > ve]
    return train, valid, test


# --------------------------------------------------------------------------- #
# Metrics (same definition as the notebook: MAPE masks tiny prices)
# --------------------------------------------------------------------------- #
def smape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.abs(y_true) + np.abs(y_pred)
    denom[denom == 0] = 1e-9
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / denom) * 100.0)


def mape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mask = y_true > 1
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def evaluate(y_true, y_pred, name: str = "model") -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    return {
        "model": name,
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE_%": mape(y_true, y_pred),
        "sMAPE_%": smape(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
        "n": int(len(y_true)),
    }


def print_metrics(m: dict):
    print(f"  {m['model']:<24} "
          f"MAE={m['MAE']:.2f}  RMSE={m['RMSE']:.2f}  "
          f"MAPE={m['MAPE_%']:.2f}%  sMAPE={m['sMAPE_%']:.2f}%  "
          f"R2={m['R2']:.4f}  (n={m['n']})")


def append_results(metrics: dict, path: str | None = None):
    path = path or os.path.join(ARTIFACTS_DIR, "results.csv")
    row = pd.DataFrame([metrics])
    if os.path.exists(path):
        prev = pd.read_csv(path)
        prev = prev[prev["model"] != metrics["model"]]
        out = pd.concat([prev, row], ignore_index=True)
    else:
        out = row
    out.to_csv(path, index=False)
    return path


# --------------------------------------------------------------------------- #
# Geo helpers (recommendation layer)
# --------------------------------------------------------------------------- #
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def add_spatial_neighbor_features(df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Mean/std modal price of the k nearest mandis on the SAME date — the
    spatial signal a GNN learns, expressed as plain tabular features.

    Distances are precomputed once per mandi pair (mandis are static), so this
    is fast even over the full date range.
    """
    df = df.copy().reset_index(drop=True)   # integer positions == index
    mandis = df[[SERIES_KEY, "lat", "lon"]].drop_duplicates(SERIES_KEY)
    names = mandis[SERIES_KEY].to_numpy()
    lat = mandis["lat"].to_numpy(float)
    lon = mandis["lon"].to_numpy(float)
    n = len(names)
    idx_of = {nm: i for i, nm in enumerate(names)}

    # nearest-k neighbour indices per mandi (static -> precompute once)
    neigh = {}
    for i in pbar(range(n), desc="neighbours: mandis"):
        d = haversine_km(lat[i], lon[i], lat, lon)
        d[i] = np.inf
        order = np.argsort(d)[:max(1, min(k, n - 1))]
        neigh[i] = (order, d[order])

    df["_mi"] = df[SERIES_KEY].map(idx_of)
    nbr_mean = np.full(len(df), np.nan)
    nbr_std = np.full(len(df), np.nan)
    nbr_dist = np.full(len(df), np.nan)
    groups = df.groupby("date", sort=False)
    for _, grp in pbar(groups, desc="neighbours: dates", total=groups.ngroups):
        mi_arr = grp["_mi"].to_numpy()
        price_by_mi = dict(zip(mi_arr, grp["modal_price"].to_numpy(float)))
        pos_arr = grp.index.to_numpy()          # == integer positions
        for pos, mi in zip(pos_arr, mi_arr):
            order, dists = neigh[mi]
            vals = [price_by_mi[j] for j in order if j in price_by_mi]
            if vals:
                nbr_mean[pos] = np.mean(vals)
                nbr_std[pos] = np.std(vals)
                nbr_dist[pos] = np.mean(dists[:len(vals)])
    df["nbr_price_mean"] = nbr_mean
    df["nbr_price_std"] = nbr_std
    df["nbr_dist_mean"] = nbr_dist
    df = df.drop(columns=["_mi"])
    return df


# --------------------------------------------------------------------------- #
# Self-test / dataset profile
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    print("Loading & merging...")
    df = load_merged(nrows=n)
    print(f"merged shape: {df.shape}")
    print(f"date range: {df['date'].min().date()} -> {df['date'].max().date()}")
    print(f"mandis (apmc): {df['apmc'].nunique()}")
    df = build_features(df)
    print(f"after feature build (usable target rows): {df.shape}")
    feats = feature_columns(df)
    print(f"feature count: {len(feats)}")
    tr, va, te = time_split(df)
    print(f"split -> train={len(tr)} valid={len(va)} test={len(te)}")
    print("missing in features (top):")
    print(df[feats].isna().sum().sort_values(ascending=False).head(10))
