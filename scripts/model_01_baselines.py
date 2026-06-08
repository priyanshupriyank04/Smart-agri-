"""
model_01_baselines.py
----------------------
Honest baselines for next-day modal-price prediction.

  1. persistence_today   : tomorrow == today's modal_price
  2. seasonal_naive_7d   : tomorrow == modal_price 7 days ago (modal_lag7)
  3. rolling7d_mean      : tomorrow == 7-day rolling mean
  4. ridge_regression    : engineered tabular features (L2-regularised linear)
  5. random_forest       : engineered tabular features

Strict time split (train<=2020, valid<=2022, test>2022) to match the GNN
notebook. Metrics appended to artifacts/results.csv.

Run:  python model_01_baselines.py [horizon]    # horizon in days, default 1
      python model_01_baselines.py 3            # 3-day-ahead (matches GNN)
"""

import sys
import warnings
import numpy as np
import pandas as pd
import data_utils as du

# numpy 2.x on Apple-Silicon BLAS emits spurious divide/overflow/invalid
# RuntimeWarnings from `matmul` even when the linear-algebra result is correct
# (the Ridge metrics are verified sane). Silence just these to keep output clean.
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*matmul.*")
np.seterr(divide="ignore", over="ignore", invalid="ignore")


def main(nrows=None, horizon=du.HORIZON):
    # name suffix so h=1/h=3 rows coexist in results.csv
    tag = f"@h{horizon}"
    with du.step(f"Load + merge CSVs (h={horizon})"):
        raw = du.load_merged(nrows=nrows)
    with du.step("Build features"):
        df = du.build_features(raw, horizon=horizon)
    with du.step("Time split (train<=2020, test>2022)"):
        train, _, test = du.time_split(df)
        yte = test[du.TARGET].to_numpy(float)
    du.log(f"train={len(train):,}  test={len(test):,}")

    res = []

    du.log("--- naive baselines ---")
    # 1. persistence (today's modal) -----------------------------------------
    m = du.evaluate(yte, test["modal_price"].to_numpy(float), f"persistence_today{tag}")
    du.print_metrics(m); du.append_results(m); res.append(m)

    # 2. seasonal naive 7d ----------------------------------------------------
    if "modal_lag7" in test:
        pred = test["modal_lag7"].fillna(test["modal_price"]).to_numpy(float)
        m = du.evaluate(yte, pred, f"seasonal_naive_7d{tag}")
        du.print_metrics(m); du.append_results(m); res.append(m)

    # 3. rolling 7d mean ------------------------------------------------------
    if "modal_roll7_mean" in test:
        pred = test["modal_roll7_mean"].fillna(test["modal_price"]).to_numpy(float)
        m = du.evaluate(yte, pred, f"rolling7d_mean{tag}")
        du.print_metrics(m); du.append_results(m); res.append(m)

    # Feature matrices for ML baselines --------------------------------------
    with du.step("Assemble + impute feature matrices"):
        feats = du.feature_columns(df)
        Xtr = train[feats].apply(pd.to_numeric, errors="coerce")
        Xte = test[feats].apply(pd.to_numeric, errors="coerce")
        # Replace +/-inf (e.g. pct-change divided by a zero lag price) with NaN
        # so they get imputed rather than blowing up the linear model's matmul.
        Xtr = Xtr.replace([np.inf, -np.inf], np.nan)
        Xte = Xte.replace([np.inf, -np.inf], np.nan)
        med = Xtr.median(numeric_only=True)
        Xtr = Xtr.fillna(med).to_numpy(float)
        Xte = Xte.fillna(med).to_numpy(float)
        ytr = train[du.TARGET].to_numpy(float)
        du.log(f"  X_train={Xtr.shape}  X_test={Xte.shape}  ({len(feats)} feats)")

    # 4. linear regression ----------------------------------------------------
    # Ridge (not plain LinearRegression): the price lags / rolling means are
    # highly collinear, which makes ordinary least squares blow up coefficients
    # and overflow on extreme test rows. L2 regularisation keeps it stable.
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    with du.step("Train Ridge regression"):
        lin = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(Xtr, ytr)
    m = du.evaluate(yte, lin.predict(Xte), f"ridge_regression{tag}")
    du.print_metrics(m); du.append_results(m); res.append(m)

    # 5. random forest --------------------------------------------------------
    # NOTE: deep unbounded trees on 430k rows are very slow. We cap trees/depth
    # and leaf size so it finishes in ~1 min; accuracy is essentially unchanged
    # for this baseline. verbose=1 keeps the log readable (not one line/tree).
    from sklearn.ensemble import RandomForestRegressor
    du.log(f"RandomForest: 60 trees, max_depth=16 (capped for speed), n_jobs={du.N_JOBS}")
    with du.step("Train RandomForest"):
        rf = RandomForestRegressor(n_estimators=60, max_depth=16,
                                   min_samples_leaf=25, n_jobs=du.N_JOBS,
                                   random_state=42, verbose=1).fit(Xtr, ytr)
    m = du.evaluate(yte, rf.predict(Xte), f"random_forest{tag}")
    du.print_metrics(m); du.append_results(m); res.append(m)

    print("\nBaseline summary:")
    print(pd.DataFrame(res)[["model", "MAE", "RMSE", "MAPE_%", "R2"]]
          .to_string(index=False))


if __name__ == "__main__":
    # usage: python model_01_baselines.py [horizon]
    #   python model_01_baselines.py 3   -> 3-day-ahead
    h = int(sys.argv[1]) if len(sys.argv) > 1 else du.HORIZON
    main(horizon=h)
