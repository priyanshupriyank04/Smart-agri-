"""
feature_experiments.py
----------------------
Feature-engineering ablation for the next-day / 3-day modal-price forecast.

We hold the model (LightGBM) and the temporal split FIXED and only change the
FEATURE SET, so any metric change is attributable to features alone. All recipes
— including the v0 reproduction — are trained under one identical LightGBM config,
so improvements are directly comparable to the committed leaderboard
(artifacts/results.csv).

Recipes
  v0  baseline           : exactly du.feature_columns (38 numeric + apmc)  -> reproduces gbm_lightgbm
  v1  temporal + reversion: + extra lags / EWMA / momentum / z-scores / range-position / acceleration
  v2  cross-sectional     : + per-date market stats (median/mean/rel/rank/mom) + weather dynamics
  v3  best-of (v1 ∪ v2)   : the full enriched set

  Measured (production config) verdict: v1 WINS (h1 -1.0% MAE, h3 -5.8% MAE);
  v2 HURTS (global-market/weather features are noise); v3 is dragged down by v2.
  So the next rung doubles down on per-mandi temporal depth and drops the
  cross-sectional stuff:

  v4  v1 + robust/regime  : v1 + rolling medians / IQR / MACD trend / volatility
                            regime / distance-from-EMA / longer-horizon momentum
  v5  v4 + priors/cross   : v4 + expanding level prior / max-min-spread lags /
                            richer calendar / momentum×volatility interaction

Output -> artifacts/feature_experiments.csv  (+ a printed comparison vs v0)

Usage
  python scripts/feature_experiments.py                 # all recipes, h1 & h3, production config
  python scripts/feature_experiments.py --horizons 1    # next-day only
  python scripts/feature_experiments.py --recipes v0,v3 # subset
  python scripts/feature_experiments.py --fast          # quick config (smoke / iteration)
  python scripts/feature_experiments.py --no-resume     # recompute everything (ignore cache)

Resume / fallback
  Each fit's metrics are written to artifacts/feature_experiments.csv ONLY after
  it finishes. On a restart the script reads that file and SKIPS any fit already
  computed under the same LightGBM config (so a Ctrl-C halfway through costs you
  at most the one fit that was mid-training). The interrupted fit — and every fit
  after it — simply runs on the next launch. Each row is tagged with its config
  (e.g. n4000_lr0.03_es120), so a `--fast` run is never mistaken for a production
  one. Pass --no-resume to force a clean recompute of everything.
"""

from __future__ import annotations

import os
import sys
import argparse
import numpy as np
import pandas as pd
import data_utils as du

CAT = "apmc"
SK = du.SERIES_KEY
TARGET = du.TARGET
EXP_CSV = os.path.join(du.ARTIFACTS_DIR, "feature_experiments.csv")


# --------------------------------------------------------------------------- #
# Variant feature builders.
#
# The WINNING v1/v4/v5 chain now lives in data_utils — it was promoted to the
# default production feature set — so we import it here (one definition, no
# drift). v2 (cross-sectional / global-market features) HURT in the ablation and
# was NOT promoted, so it stays local to this experiment.
# --------------------------------------------------------------------------- #
V1_COLS, V4_COLS, V5_COLS = du.V1_COLS, du.V4_COLS, du.V5_COLS
add_v1, add_v4, add_v5 = du.add_v1, du.add_v4, du.add_v5

V2_COLS = [
    "mkt_median", "mkt_mean", "rel_to_mkt", "diff_to_mkt",
    "price_rank_pct", "mkt_median_diff1",
    "t2m_diff1", "tp_lag1", "tp_roll7_sum",
]


def add_v2(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional (same-day, all-mandi) market stats + weather dynamics.

    Same-day market info is KNOWN at prediction time (we predict tomorrow), so
    using it is not leakage.
    """
    gd = df.groupby("date", sort=False)["modal_price"]
    df["mkt_median"] = gd.transform("median")
    df["mkt_mean"] = gd.transform("mean")
    df["rel_to_mkt"] = df["modal_price"] / df["mkt_median"].replace(0, np.nan)
    df["diff_to_mkt"] = df["modal_price"] - df["mkt_median"]
    df["price_rank_pct"] = gd.rank(pct=True)
    # market-wide momentum: day-over-day change in the cross-sectional median
    md = df.groupby("date")["mkt_median"].first().sort_index()
    df["mkt_median_diff1"] = df["date"].map(md.diff())
    # weather dynamics (per mandi)
    g = df.groupby(SK, sort=False)
    df["t2m_diff1"] = df["t2m"] - g["t2m"].shift(1)
    df["tp_lag1"] = g["tp"].shift(1)
    df["tp_roll7_sum"] = g["tp"].transform(
        lambda s: s.rolling(7, min_periods=1).sum())
    return df


def build_all(df: pd.DataFrame, horizon: int, verbose: bool = True):
    """Build v0 features + every variant column, then row-filter by target gap.

    Returns (modelling_df, v0_feature_list). The v0 list is captured BEFORE the
    variant columns are added so it stays the canonical 38 (du.feature_columns
    would otherwise sweep up modal_lag21 etc. by prefix).
    """
    n0 = len(df)
    if verbose:
        du.log(f"  [feat] horizon={horizon}: target + calendar + base series (v0) on {n0:,} rows ...")
    df = du.add_target(df, horizon=horizon)
    df = du.add_calendar_features(df)
    df = du.add_series_features(df)
    # extended=False -> the pristine v0 baseline (38), NOT the promoted v5 set.
    v0_feats = du.feature_columns(df, extended=False)
    if verbose:
        du.log(f"  [feat] v0 ready: {len(v0_feats)} numeric feats. "
               f"adding v1 ({len(V1_COLS)} temporal/reversion cols) ...")
    df = add_v1(df)
    if verbose:
        du.log(f"  [feat] adding v2 ({len(V2_COLS)} cross-sectional + weather cols) ...")
    df = add_v2(df)
    if verbose:
        du.log(f"  [feat] adding v4 ({len(V4_COLS)} robust/regime/trend cols) "
               f"+ v5 ({len(V5_COLS)} prior/cross/calendar cols) ...")
    df = add_v4(df)
    df = add_v5(df)
    df = df.replace([np.inf, -np.inf], np.nan)
    max_gap = du.MAX_TARGET_GAP_DAYS * horizon
    mask = df[TARGET].notna() & df["target_gap_days"].between(1, max_gap)
    out = df[mask].reset_index(drop=True)
    if verbose:
        ncols = len(v0_feats) + len(V1_COLS) + len(V2_COLS) + len(V4_COLS) + len(V5_COLS)
        du.log(f"  [feat] kept {len(out):,}/{n0:,} rows after target-gap filter "
               f"({len(out)/max(n0,1):.0%}); total engineered cols available={ncols}")
    return out, v0_feats


def recipe_features(recipe: str, v0_feats: list[str]) -> list[str]:
    if recipe == "v0":
        return list(v0_feats)
    if recipe == "v1":
        return v0_feats + V1_COLS
    if recipe == "v2":
        return v0_feats + V2_COLS
    if recipe == "v3":
        return v0_feats + V1_COLS + V2_COLS
    if recipe == "v4":                                  # v1 + robust/regime/trend
        return v0_feats + V1_COLS + V4_COLS
    if recipe == "v5":                                  # v4 + priors/cross/calendar
        return v0_feats + V1_COLS + V4_COLS + V5_COLS
    raise ValueError(f"unknown recipe {recipe}")


# --------------------------------------------------------------------------- #
# Train / evaluate one (recipe, horizon)
# --------------------------------------------------------------------------- #
def _prep(d, feats):
    X = d[feats + [CAT]].copy()
    for c in feats:
        X[c] = pd.to_numeric(X[c], errors="coerce")   # LightGBM handles NaN natively
    X[CAT] = X[CAT].astype("category")
    return X


def _make_round_bar(total, desc):
    """A LightGBM callback that drives a live tqdm bar over boosting rounds,
    showing the validation L1 as a postfix. No-op (returns None) if tqdm is
    missing. Has a `.close()` so the caller can finalise it after early stop.
    """
    try:
        from tqdm.auto import tqdm
    except Exception:
        return None

    class _RoundBar:
        order = 99   # run after early_stopping / log_evaluation callbacks

        def __init__(self):
            self.bar = tqdm(total=total, desc=f"  {desc} rounds",
                            leave=False, unit="round", dynamic_ncols=True)

        def __call__(self, env):
            self.bar.update((env.iteration + 1) - self.bar.n)
            if env.evaluation_result_list:
                try:
                    self.bar.set_postfix_str(
                        f"valid_l1={env.evaluation_result_list[0][2]:.2f}")
                except Exception:
                    pass

        def close(self):
            try:
                self.bar.close()
            except Exception:
                pass

    return _RoundBar()


def train_eval(train, valid, test, feats, name, cfg):
    import lightgbm as lgb
    Xtr, Xva, Xte = _prep(train, feats), _prep(valid, feats), _prep(test, feats)
    ytr = train[TARGET].to_numpy(float)
    yva = valid[TARGET].to_numpy(float)
    yte = test[TARGET].to_numpy(float)
    du.log(f"    [{name}] X_train={Xtr.shape}  X_test={Xte.shape}  "
           f"-> LightGBM (<= {cfg['n']} rounds, early-stop {cfg['early']}, "
           f"round log every 200) ...")
    model = lgb.LGBMRegressor(
        objective="regression_l1", n_estimators=cfg["n"], learning_rate=cfg["lr"],
        num_leaves=255, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
        min_child_samples=40, random_state=42, n_jobs=du.N_JOBS)
    callbacks = [lgb.early_stopping(cfg["early"]), lgb.log_evaluation(200)]
    round_bar = _make_round_bar(cfg["n"], name)
    if round_bar is not None:
        callbacks.append(round_bar)
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="l1",
              categorical_feature=[CAT], callbacks=callbacks)
    if round_bar is not None:
        round_bar.close()
    m = du.evaluate(yte, model.predict(Xte), name)
    m["nfeats"] = len(feats) + 1   # + apmc
    m["best_iter"] = int(getattr(model, "best_iteration_", 0) or 0)
    return m


EXP_COLS = ["model", "MAE", "RMSE", "MAPE_%", "sMAPE_%", "R2", "n",
            "nfeats", "best_iter", "cfg"]


def cfg_tag(cfg: dict) -> str:
    """Compact, filesystem-safe tag identifying the training config. Resume
    only skips a fit whose cached row carries the SAME tag, so a `--fast` run
    never gets confused with a production run."""
    return f"n{cfg['n']}_lr{cfg['lr']}_es{cfg['early']}"


def append_exp(metrics: dict):
    row = pd.DataFrame([{k: metrics.get(k) for k in EXP_COLS}])
    if os.path.exists(EXP_CSV):
        prev = pd.read_csv(EXP_CSV)
        prev = prev[prev["model"] != metrics["model"]]   # one row per model name
        out = pd.concat([prev, row], ignore_index=True)
    else:
        out = row
    out.to_csv(EXP_CSV, index=False)


def read_done(tag: str) -> dict:
    """Return {model_name: row_dict} for fits already completed under `tag`.

    A row counts as done only if its `cfg` matches the current config, so
    resuming with a different config recomputes rather than reusing stale rows.
    Old CSVs without a `cfg` column are treated as not-done (safe recompute).
    """
    if not os.path.exists(EXP_CSV):
        return {}
    try:
        df = pd.read_csv(EXP_CSV)
    except Exception:
        return {}
    if "cfg" not in df.columns:
        return {}
    df = df[df["cfg"] == tag]
    return {r["model"]: r.to_dict() for _, r in df.iterrows()}


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def main(horizons, recipes, cfg, resume=True):
    import time
    ntask = len(horizons) * len(recipes)
    tag = cfg_tag(cfg)
    t0 = time.time()
    du.log("=" * 70)
    du.log(f"FEATURE-ENGINEERING ABLATION  |  {len(recipes)} recipes × "
           f"{len(horizons)} horizons = {ntask} LightGBM fits")
    du.log(f"  recipes  = {recipes}")
    du.log(f"  horizons = {list(horizons)} (days ahead)")
    du.log(f"  LightGBM = n_estimators<={cfg['n']}  lr={cfg['lr']}  "
           f"early_stop={cfg['early']}  num_leaves=255  objective=regression_l1")
    du.log(f"  variant cols: v1 adds {len(V1_COLS)} | v2 adds {len(V2_COLS)} "
           f"| v3 adds {len(V1_COLS) + len(V2_COLS)}")
    du.log(f"  config tag = {tag}  |  resume = {resume}")

    # Resume: which (recipe@horizon) fits are already computed under THIS config?
    already = read_done(tag) if resume else {}
    if already:
        du.log(f"  RESUME: {len(already)} cached fit(s) found for this config "
               f"-> {sorted(already)} (will be skipped)")
    du.log("=" * 70)

    # overall progress bar across every (horizon, recipe) fit
    try:
        from tqdm.auto import tqdm
        task_bar = tqdm(total=ntask, desc="ALL EXPERIMENTS", unit="fit",
                        dynamic_ncols=True)
    except Exception:
        task_bar = None

    # seed the v0-baseline-MAE map from cache so ΔMAE logging works even when a
    # horizon's v0 was computed in an earlier (stopped) run.
    v0_mae = {h: float(already[f"v0@h{h}"]["MAE"])
              for h in horizons if f"v0@h{h}" in already}

    # If every fit is cached, skip the (otherwise needed) CSV load entirely.
    all_names = [f"{r}@h{h}" for h in horizons for r in recipes]
    if resume and all(n in already for n in all_names):
        du.log("All requested fits already computed for this config — nothing to "
               "train. Re-printing the comparison from cache.")
        if task_bar is not None:
            task_bar.update(ntask); task_bar.close()
        _print_comparison(horizons, tag)
        return

    with du.step("Load + merge CSVs"):
        raw = du.load_merged()

    done = 0
    for h in horizons:
        du.log("#" * 70)
        du.log(f"#  HORIZON h={h}  —  predicting {h} day(s) ahead")
        du.log("#" * 70)
        h_names = [f"{r}@h{h}" for r in recipes]

        # Skip the per-horizon feature build if every recipe here is cached.
        if resume and all(n in already for n in h_names):
            du.log(f"  all {len(recipes)} recipes for h={h} already cached "
                   f"-> skipping feature build")
            for r in recipes:
                done += 1
                name = f"{r}@h{h}"
                du.log(f"[fit {done}/{ntask}]  {name}  -- SKIP (cached, "
                       f"MAE={float(already[name]['MAE']):.2f})")
                if task_bar is not None:
                    task_bar.update(1)
            continue

        with du.step(f"Build all features (h={h})"):
            df, v0_feats = build_all(raw.copy(), horizon=h)
        train, valid, test = du.time_split(df)
        du.log(f"  split -> train={len(train):,}  valid={len(valid):,}  "
               f"test={len(test):,}  | v0={len(v0_feats)} numeric feats")

        for r in recipes:
            done += 1
            name = f"{r}@h{h}"

            # Resume: skip this exact fit if it's already in the cache.
            if resume and name in already:
                cached = already[name]
                du.log(f"[fit {done}/{ntask}]  {name}  -- SKIP (already computed, "
                       f"MAE={float(cached['MAE']):.2f}, cfg={tag})")
                if r == "v0":
                    v0_mae[h] = float(cached["MAE"])
                if task_bar is not None:
                    task_bar.update(1)
                continue

            feats = recipe_features(r, v0_feats)
            elapsed = time.time() - t0
            eta = (elapsed / done) * (ntask - done)
            du.log("-" * 70)
            du.log(f"[fit {done}/{ntask}]  {name}  |  {len(feats) + 1} feats "
                   f"(incl apmc)  |  elapsed {du._fmt(elapsed)}  ETA {du._fmt(eta)}")
            du.log("-" * 70)
            try:
                with du.step(f"Train+eval {name}"):
                    m = train_eval(train, valid, test, feats, name, cfg)
                m["cfg"] = tag
                du.print_metrics(m)
                if r == "v0":
                    v0_mae[h] = m["MAE"]
                if h in v0_mae:
                    d = m["MAE"] - v0_mae[h]
                    pct = 100.0 * d / v0_mae[h]
                    flag = "IMPROVED" if d < 0 else ("same" if abs(d) < 1e-9 else "worse")
                    du.log(f"    vs v0@h{h}: ΔMAE={d:+.2f} ({pct:+.2f}%) [{flag}]  "
                           f"best_iter={m['best_iter']}  nfeats={m['nfeats']}")
                append_exp(m)   # written only on success -> safe resume point
            except Exception as e:
                du.log(f"✗ {name} failed: {e}")
            if task_bar is not None:
                task_bar.update(1)

    if task_bar is not None:
        task_bar.close()
    du.log(f"All {ntask} fits done in {du._fmt(time.time() - t0)}. "
           f"Results -> {EXP_CSV}")
    _print_comparison(horizons, tag)


def _print_comparison(horizons, tag=None):
    if not os.path.exists(EXP_CSV):
        return
    res = pd.read_csv(EXP_CSV)
    # Only compare rows from the current config, so a fast run's rows never mix
    # into a production comparison (and vice-versa).
    if tag is not None and "cfg" in res.columns:
        res = res[res["cfg"] == tag]
    if res.empty:
        return
    res["recipe"] = res["model"].str.split("@").str[0]
    res["h"] = res["model"].str.extract(r"@h(\d+)")[0].astype(int)

    lines = ["", "=" * 84,
             "  FEATURE-ENGINEERING ABLATION — LightGBM, identical config, vary features only",
             "=" * 84,
             "  ΔMAE / Δ% are vs the v0 baseline within the same horizon "
             "(negative = better).", ""]
    header = (f"{'recipe':<8}{'MAE':>9}{'RMSE':>9}{'MAPE%':>8}{'R2':>9}"
              f"{'nfeat':>7}{'ΔMAE':>9}{'Δ%':>8}")
    order = {"v0": 0, "v1": 1, "v2": 2, "v3": 3, "v4": 4, "v5": 5}
    for h in sorted(set(res["h"]) & set(horizons)):
        g = res[res["h"] == h].copy()
        g["o"] = g["recipe"].map(order).fillna(9)
        g = g.sort_values("o")
        base = g[g["recipe"] == "v0"]["MAE"]
        base = float(base.iloc[0]) if len(base) else np.nan
        lines += ["-" * 84, f"HORIZON h={h}", "-" * 84, header]
        best_recipe, best_mae = None, np.inf
        for _, r in g.iterrows():
            dmae = r["MAE"] - base
            dpct = 100.0 * dmae / base if base == base else np.nan
            star = "  <= best" if r["MAE"] < best_mae else ""
            if r["MAE"] < best_mae:
                best_mae, best_recipe = r["MAE"], r["recipe"]
            lines.append(
                f"{r['recipe']:<8}{r['MAE']:>9.2f}{r['RMSE']:>9.2f}"
                f"{r['MAPE_%']:>8.2f}{r['R2']:>9.4f}{int(r['nfeats']):>7}"
                f"{dmae:>+9.2f}{dpct:>+7.2f}%")
        lines.append(f">> best @h{h}: {best_recipe} (MAE={best_mae:.2f})")
        lines.append("")
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(du.ARTIFACTS_DIR, "feature_experiments.txt"), "w") as f:
        f.write(report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default="1,3")
    ap.add_argument("--recipes", default="v0,v1,v2,v3,v4,v5")
    ap.add_argument("--fast", action="store_true",
                    help="quick config for smoke/iteration (not for final numbers)")
    ap.add_argument("--no-resume", action="store_true",
                    help="recompute every fit even if a cached result exists "
                         "(default: resume — skip fits already in feature_experiments.csv)")
    a = ap.parse_args()
    hs = [int(x) for x in a.horizons.split(",") if x.strip()]
    rs = [x.strip() for x in a.recipes.split(",") if x.strip()]
    # Production config mirrors model_02 (n=4000, lr=0.03, early=120) so v0
    # reproduces the committed gbm_lightgbm numbers.
    config = (dict(n=600, lr=0.05, early=60) if a.fast
              else dict(n=4000, lr=0.03, early=120))
    main(hs, rs, config, resume=not a.no_resume)
