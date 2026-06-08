"""
model_02_lightgbm.py
--------------------
PRIMARY contender to beat the GNN: gradient-boosted trees on the engineered
price + weather + calendar features, with `apmc` (mandi) as a native
categorical.

Tries LightGBM, then XGBoost, then sklearn HistGradientBoosting — runs in any
environment. Early stopping on the temporal validation slice.

Run:  python model_02_lightgbm.py [horizon]   # horizon in days, default 1
      python model_02_lightgbm.py 3           # 3-day-ahead
"""

import os
import sys
import numpy as np
import pandas as pd
import data_utils as du

CAT = "apmc"


def _prep(d, feats):
    X = d[feats + [CAT]].copy()
    for c in feats:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    X[CAT] = X[CAT].astype("category")
    return X


def train_lightgbm(Xtr, ytr, Xva, yva):
    import lightgbm as lgb
    model = lgb.LGBMRegressor(
        objective="regression_l1", n_estimators=4000, learning_rate=0.03,
        num_leaves=255, feature_fraction=0.8, bagging_fraction=0.8,
        bagging_freq=1, min_child_samples=40, random_state=42, n_jobs=du.N_JOBS)
    bar = du.lgb_progress(4000, "LightGBM rounds")   # live tqdm bar over rounds
    cbs = [lgb.early_stopping(120), lgb.log_evaluation(200)] + ([bar] if bar else [])
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="l1",
              categorical_feature=[CAT], callbacks=cbs)
    if bar:
        bar.close()
    return model, "lightgbm"


def train_xgboost(Xtr, ytr, Xva, yva):
    import xgboost as xgb
    bar = du.xgb_progress(4000, "XGBoost rounds")    # live tqdm bar over rounds
    model = xgb.XGBRegressor(
        objective="reg:absoluteerror", n_estimators=4000, learning_rate=0.03,
        max_depth=9, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        tree_method="hist", enable_categorical=True,
        early_stopping_rounds=120, random_state=42, n_jobs=du.N_JOBS,
        callbacks=([bar] if bar else None))
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=200)
    return model, "xgboost"


def main(nrows=None, horizon=du.HORIZON):
    tag = f"@h{horizon}"
    with du.step(f"Load + merge CSVs (h={horizon})"):
        raw = du.load_merged(nrows=nrows)
    with du.step("Build features"):
        df = du.build_features(raw, horizon=horizon)
    feats = du.feature_columns(df)
    with du.step("Time split (train<=2020, valid<=2022, test>2022)"):
        train, valid, test = du.time_split(df)
    du.log(f"train={len(train):,} valid={len(valid):,} test={len(test):,} "
           f"| {len(feats)} numeric + 1 categorical (apmc)")

    ytr, yva, yte = (train[du.TARGET].to_numpy(float),
                     valid[du.TARGET].to_numpy(float),
                     test[du.TARGET].to_numpy(float))

    model = backend = None
    try:
        with du.step("Prep matrices (categorical=apmc)"):
            Xtr, Xva, Xte = _prep(train, feats), _prep(valid, feats), _prep(test, feats)
        du.log("Training LightGBM (early stopping on valid; logs every 200 rounds) ...")
        with du.step("Train LightGBM"):
            model, backend = train_lightgbm(Xtr, ytr, Xva, yva)
    except Exception as e:
        du.log(f"[lightgbm unavailable: {e}] trying xgboost")
        try:
            Xtr, Xva, Xte = _prep(train, feats), _prep(valid, feats), _prep(test, feats)
            with du.step("Train XGBoost"):
                model, backend = train_xgboost(Xtr, ytr, Xva, yva)
        except Exception as e2:
            du.log(f"[xgboost unavailable: {e2}] using HistGBM")
            from sklearn.ensemble import HistGradientBoostingRegressor

            def enc(d):
                X = d[feats].apply(pd.to_numeric, errors="coerce")
                X[CAT] = d[CAT].astype("category").cat.codes
                return X.fillna(X.median(numeric_only=True)).to_numpy(float)
            Xtr, Xte = enc(train), enc(test)
            with du.step("Train HistGBM"):
                model = HistGradientBoostingRegressor(
                    loss="absolute_error", max_iter=1500, learning_rate=0.05,
                    max_leaf_nodes=255, l2_regularization=1.0, random_state=42,
                    verbose=1)
                model.fit(Xtr, ytr)
            backend = "hist_gbm"

    # free the train/valid matrices before predicting on test (lower peak RAM)
    import gc
    try:
        del Xtr, Xva, ytr, yva
    except NameError:
        pass
    gc.collect()

    du.log(f"Backend: {backend} — evaluating on test ...")
    m = du.evaluate(yte, model.predict(Xte), f"gbm_{backend}{tag}")
    du.print_metrics(m); du.append_results(m)

    try:
        imp = getattr(model, "feature_importances_", None)
        if imp is not None:
            names = feats + [CAT] if backend != "hist_gbm" else feats + [CAT]
            fi = pd.Series(imp, index=names).sort_values(ascending=False)
            print("\nTop 15 features:\n", fi.head(15).to_string())
            fi.to_csv(os.path.join(du.ARTIFACTS_DIR, f"feat_importance_{backend}.csv"))
    except Exception as e:
        print(f"(feature importance skipped: {e})")

    try:
        import joblib
        # horizon in the filename so h=1 and h=3 models don't clobber each other.
        # recommend.py uses ONLY the next-day (h=1) model (no suffix).
        suffix = "" if horizon == 1 else f"_h{horizon}"
        path = os.path.join(du.ARTIFACTS_DIR, f"model_gbm_{backend}{suffix}.joblib")
        joblib.dump({"model": model, "feats": feats, "cat": CAT,
                     "backend": backend, "horizon": horizon}, path)
        print(f"Saved -> {path}")
    except Exception as e:
        print(f"(model not persisted: {e})")
    return m


if __name__ == "__main__":
    # usage: python model_02_lightgbm.py [horizon]
    h = int(sys.argv[1]) if len(sys.argv) > 1 else du.HORIZON
    main(horizon=h)
