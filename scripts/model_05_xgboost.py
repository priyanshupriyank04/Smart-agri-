"""
model_05_xgboost.py
-------------------
XGBoost regressor as a first-class contender (sibling of model_02's LightGBM),
on the same engineered price + weather + calendar features with `apmc` (mandi)
as a native categorical.

Why a separate file: in model_02, XGBoost is only a *fallback* that never runs
when LightGBM is present. This runs XGBoost explicitly so it appears in the
leaderboard next to LightGBM, letting us compare the two boosters directly.

Memory-optimised choices (XGBoost is the heaviest of our learners):
  * downcast feature matrix to float32 (halves RAM vs float64)
  * `apmc` passed as native `category` dtype (no one-hot blow-up)
  * `tree_method="hist"` + `max_bin=256` (histogram booster, low memory)
  * after fitting, free the train/valid matrices before predicting on test
  * early stopping on the temporal validation slice so we don't grow 4000 trees

Run:  python model_05_xgboost.py [horizon]
      python model_05_xgboost.py 3    # 3-day-ahead
"""

import os
import sys
import gc
import numpy as np
import pandas as pd
import data_utils as du

CAT = "apmc"


def _prep(d, feats):
    """Build a memory-light frame: float32 numerics + categorical apmc."""
    X = d[feats + [CAT]].copy()
    for c in feats:
        # to_numeric then downcast to float32 — half the memory of float64
        X[c] = pd.to_numeric(X[c], errors="coerce").astype("float32")
    X[CAT] = X[CAT].astype("category")
    return X


def main(nrows=None, horizon=du.HORIZON):
    tag = f"@h{horizon}"
    with du.step(f"Load + merge CSVs (h={horizon})"):
        raw = du.load_merged(nrows=nrows)
    with du.step("Build features"):
        df = du.build_features(raw, horizon=horizon)
    del raw; gc.collect()

    feats = du.feature_columns(df)
    with du.step("Time split (train<=2020, valid<=2022, test>2022)"):
        train, valid, test = du.time_split(df)
    du.log(f"train={len(train):,} valid={len(valid):,} test={len(test):,} "
           f"| {len(feats)} numeric + 1 categorical (apmc)")

    ytr = train[du.TARGET].to_numpy("float32")
    yva = valid[du.TARGET].to_numpy("float32")
    yte = test[du.TARGET].to_numpy("float32")

    try:
        import xgboost as xgb
    except Exception as e:
        du.log(f"XGBoost not installed ({e}). `pip install xgboost` to enable. Skipping.")
        return None

    with du.step("Prep matrices (float32, categorical=apmc)"):
        Xtr, Xva, Xte = _prep(train, feats), _prep(valid, feats), _prep(test, feats)
        # release the big source frames; keep only the model matrices
        del train, valid, test, df; gc.collect()

    du.log("Training XGBoost (hist booster, early stopping on valid; "
           "logs every 200 rounds) ...")
    with du.step("Train XGBoost"):
        bar = du.xgb_progress(4000, "XGBoost rounds")   # live tqdm bar over rounds
        model = xgb.XGBRegressor(
            objective="reg:absoluteerror",   # MAE-aligned, robust to price spikes
            n_estimators=4000,
            learning_rate=0.03,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_lambda=1.0,
            tree_method="hist",              # low-memory histogram booster
            max_bin=256,
            enable_categorical=True,         # native apmc handling, no one-hot
            early_stopping_rounds=120,
            eval_metric="mae",
            random_state=42,
            n_jobs=du.N_JOBS,
            callbacks=([bar] if bar else None),
        )
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=200)
    best = getattr(model, "best_iteration", None)
    if best is not None:
        du.log(f"  best_iteration={best} (early-stopped)")

    # free train/valid before the test prediction to keep peak RAM low
    del Xtr, Xva, ytr, yva; gc.collect()

    du.log("Evaluating on test ...")
    m = du.evaluate(yte, model.predict(Xte), f"gbm_xgboost{tag}")
    du.print_metrics(m); du.append_results(m)

    # feature importance (best effort)
    try:
        imp = model.feature_importances_
        fi = pd.Series(imp, index=feats + [CAT]).sort_values(ascending=False)
        print("\nTop 15 features:\n", fi.head(15).to_string())
        fi.to_csv(os.path.join(du.ARTIFACTS_DIR, "feat_importance_xgboost.csv"))
    except Exception as e:
        print(f"(feature importance skipped: {e})")

    # persist (only the next-day h=1 model is used by recommend.py; h=3 carries
    # a _h3 suffix so it doesn't clobber the next-day one)
    try:
        import joblib
        suffix = "" if horizon == 1 else f"_h{horizon}"
        path = os.path.join(du.ARTIFACTS_DIR, f"model_gbm_xgboost{suffix}.joblib")
        joblib.dump({"model": model, "feats": feats, "cat": CAT,
                     "backend": "xgboost", "horizon": horizon}, path)
        print(f"Saved -> {path}")
    except Exception as e:
        print(f"(model not persisted: {e})")
    return m


if __name__ == "__main__":
    # usage: python model_05_xgboost.py [horizon]
    h = int(sys.argv[1]) if len(sys.argv) > 1 else du.HORIZON
    main(horizon=h)
