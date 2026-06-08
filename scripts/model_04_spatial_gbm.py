"""
model_04_spatial_gbm.py
-----------------------
"GNN-lite": the gradient-boosting model from model_02 PLUS spatial neighbour
features — mean/std modal price of the k nearest mandis on the same date.

This injects the spatial message-passing signal a T-GCN learns, but as plain
interpretable tabular features that train in seconds. Usually captures most of
the GNN's benefit at a fraction of the cost.

Run:  python model_04_spatial_gbm.py [horizon] [k]   # defaults: horizon=1, k=5
      python model_04_spatial_gbm.py 3               # 3-day-ahead (matches GNN)
"""

import os
import sys
import numpy as np
import pandas as pd
import data_utils as du

CAT = "apmc"
SPATIAL = ["nbr_price_mean", "nbr_price_std", "nbr_dist_mean"]


def main(nrows=None, k=5, horizon=du.HORIZON):
    tag = f"@h{horizon}"
    with du.step(f"Load + merge CSVs (h={horizon})"):
        df = du.load_merged(nrows=nrows)
    du.log(f"Spatial neighbour features (k={k}) — two bars below (mandis, then dates):")
    with du.step("Spatial neighbour features"):
        df = du.add_spatial_neighbor_features(df, k=k)
    with du.step("Build features"):
        df = du.build_features(df, horizon=horizon)

    feats = du.feature_columns(df) + [c for c in SPATIAL if c in df.columns]
    with du.step("Time split"):
        train, valid, test = du.time_split(df)
    du.log(f"train={len(train):,} valid={len(valid):,} test={len(test):,} "
           f"| {len(feats)} numeric features (incl. 3 spatial)")

    ytr, yva, yte = (train[du.TARGET].to_numpy(float),
                     valid[du.TARGET].to_numpy(float),
                     test[du.TARGET].to_numpy(float))

    def prep(d):
        X = d[feats + [CAT]].copy()
        for c in feats:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        X[CAT] = X[CAT].astype("category")
        return X

    backend = model = None
    try:
        import lightgbm as lgb
        with du.step("Prep matrices"):
            Xtr, Xva, Xte = prep(train), prep(valid), prep(test)
        du.log("Training LightGBM (early stopping; logs every 200 rounds) ...")
        with du.step("Train LightGBM"):
            model = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=4000, learning_rate=0.03,
                num_leaves=255, feature_fraction=0.8, bagging_fraction=0.8,
                bagging_freq=1, min_child_samples=40, random_state=42,
                n_jobs=du.N_JOBS)
            bar = du.lgb_progress(4000, "spatial LightGBM rounds")
            cbs = ([lgb.early_stopping(120), lgb.log_evaluation(200)]
                   + ([bar] if bar else []))
            model.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="l1",
                      categorical_feature=[CAT], callbacks=cbs)
            if bar:
                bar.close()
        backend = "lightgbm"
    except Exception as e:
        du.log(f"[lightgbm unavailable: {e}] using HistGBM")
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

    m = du.evaluate(yte, model.predict(Xte), f"spatial_gbm_{backend}{tag}")
    du.print_metrics(m); du.append_results(m)

    try:
        import joblib
        suffix = "" if horizon == 1 else f"_h{horizon}"
        path = os.path.join(du.ARTIFACTS_DIR,
                            f"model_spatial_gbm_{backend}{suffix}.joblib")
        joblib.dump({"model": model, "feats": feats, "cat": CAT,
                     "backend": backend, "k": k, "horizon": horizon}, path)
        print(f"Saved -> {path}")
    except Exception as e:
        print(f"(model not persisted: {e})")
    return m


if __name__ == "__main__":
    # usage: python model_04_spatial_gbm.py [horizon] [k]   (defaults: 1, 5)
    h = int(sys.argv[1]) if len(sys.argv) > 1 else du.HORIZON
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    main(k=k, horizon=h)
