"""
recommend.py
------------
The suggestion layer from the project goal:

    "Predict next day's prices for all mandi nodes, then overlay a suggestion
     layer that tells the farmer WHICH MANDI TO SELL TO, based on distance,
     prices and weather."

The dataset is single-commodity (one price series per mandi/apmc), so we rank
ALL mandis. For each mandi we:

  1. predict next-day modal price (trained GBM from model_02; falls back to a
     transparent rolling-7d heuristic if no model has been trained yet),
  2. subtract transport cost from the farmer to that mandi (haversine distance),
  3. subtract a weather-risk penalty at the destination mandi (heavy rain `tp`
     or extreme heat `t2m`),

then rank by NET realisable price per quintal. Every term is explainable.

CLI:
    python recommend.py --lat 30.2 --lon 74.2 --topn 5 --max-distance 150 --quantity 10

Import:
    from recommend import recommend_mandis
    recommend_mandis(lat, lon, topn=5)
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd
import data_utils as du

# Economic / risk parameters (tune to local reality) ------------------------ #
TRANSPORT_COST_PER_KM_PER_QUINTAL = 1.5    # Rs per km per quintal
RAIN_RISK_THRESHOLD = 15.0                 # `tp` units -> handling/spoilage risk
RAIN_PENALTY_PER_QUINTAL = 25.0
HEAT_RISK_THRESHOLD_C = 38.0               # `t2m` (deg C) -> quality-loss risk
HEAT_PENALTY_PER_QUINTAL = 15.0


def _load_predictor():
    """Return (predict_fn, label).

    predict_fn takes a FEATURE-READY dataframe (output of du.build_features,
    one row per mandi) and returns next-day price predictions.
    """
    # Only the next-day (horizon=1) GBM model. The 3-day models carry a `_h3`
    # suffix and must NOT be used for the next-day recommendation.
    cands = [p for p in sorted(glob.glob(
                 os.path.join(du.ARTIFACTS_DIR, "model_gbm_*.joblib")))
             if "_h" not in os.path.basename(p)]
    # Prefer LightGBM (our designated primary) if both LightGBM + XGBoost exist.
    cands.sort(key=lambda p: ("lightgbm" not in os.path.basename(p),
                              os.path.basename(p)))
    if cands:
        try:
            import joblib
            b = joblib.load(cands[0])   # preferred model (LightGBM first)
            model, feats, cat = b["model"], b["feats"], b["cat"]
            backend = b.get("backend", "gbm")

            def predict(rows):
                if backend == "hist_gbm":
                    X = rows[feats].apply(pd.to_numeric, errors="coerce")
                    X[cat] = rows[cat].astype("category").cat.codes
                    X = X.fillna(X.median(numeric_only=True))
                    return model.predict(X.to_numpy(float))
                X = rows[feats + [cat]].copy()
                for c in feats:
                    X[c] = pd.to_numeric(X[c], errors="coerce")
                X[cat] = X[cat].astype("category")
                return model.predict(X)
            return predict, f"model:{backend}"
        except Exception as e:
            print(f"(could not load trained model: {e}; using heuristic)")

    def predict(rows):
        base = rows["modal_roll7_mean"].fillna(rows["modal_price"])
        return base.to_numpy(float)
    return predict, "heuristic:rolling7d"


def weather_penalty(row):
    pen, reasons = 0.0, []
    tp = float(row.get("tp", 0) or 0)
    t2m = float(row.get("t2m", 0) or 0)
    if tp > RAIN_RISK_THRESHOLD:
        pen += RAIN_PENALTY_PER_QUINTAL
        reasons.append(f"heavy rain (tp={tp:.0f})")
    if t2m > HEAT_RISK_THRESHOLD_C:
        pen += HEAT_PENALTY_PER_QUINTAL
        reasons.append(f"high temp ({t2m:.0f}C)")
    return pen, "; ".join(reasons)


def recommend_mandis(lat, lon, topn=5, max_distance_km=None,
                     quantity_quintal=1.0, df=None):
    """Rank mandis to sell at, for a farmer at (lat, lon)."""
    if df is None:
        df = du.load_merged()
    predict_fn, label = _load_predictor()

    # Build features over full history, then keep the latest row per mandi so
    # every lag/rolling feature the model needs is populated.
    feat = du.build_features(df.copy())
    latest = (feat.sort_values("date")
              .groupby(du.SERIES_KEY, as_index=False).tail(1)
              .reset_index(drop=True))

    latest["pred_price"] = predict_fn(latest)
    latest["distance_km"] = du.haversine_km(
        lat, lon, latest["lat"].to_numpy(float), latest["lon"].to_numpy(float))
    if max_distance_km:
        latest = latest[latest["distance_km"] <= max_distance_km].copy()
        if latest.empty:
            raise ValueError(f"No mandi within {max_distance_km} km.")

    latest["transport_cost"] = (latest["distance_km"]
                                * TRANSPORT_COST_PER_KM_PER_QUINTAL)
    pens, notes = zip(*(weather_penalty(r) for _, r in latest.iterrows()))
    latest["weather_penalty"] = pens
    latest["weather_note"] = notes
    latest["net_price_per_quintal"] = (latest["pred_price"]
                                       - latest["transport_cost"]
                                       - latest["weather_penalty"])
    latest["net_total"] = latest["net_price_per_quintal"] * quantity_quintal

    cols = ["apmc", "distance_km", "pred_price", "transport_cost",
            "weather_penalty", "weather_note", "net_price_per_quintal", "net_total"]
    out = (latest.sort_values("net_price_per_quintal", ascending=False)
           [cols].head(topn).reset_index(drop=True))
    out.attrs["model"] = label
    return out


def _cli():
    ap = argparse.ArgumentParser(description="Recommend best mandi to sell to.")
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--topn", type=int, default=5)
    ap.add_argument("--max-distance", type=float, default=None)
    ap.add_argument("--quantity", type=float, default=1.0)
    args = ap.parse_args()
    res = recommend_mandis(args.lat, args.lon, topn=args.topn,
                           max_distance_km=args.max_distance,
                           quantity_quintal=args.quantity)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", None)
    print(f"\nPrice model: {res.attrs.get('model')}")
    print(f"Top {len(res)} mandis (farmer @ {args.lat},{args.lon}):\n")
    print(res.to_string(index=False))
    print("\nnet = predicted next-day price - transport cost "
          "- weather penalty (per quintal)")


if __name__ == "__main__":
    _cli()
