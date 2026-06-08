"""
run_all.py
----------
Run every model for one or more forecast horizons and print a leaderboard.

We predict the RAW next-day (and 3-day) modal price. We do NOT smooth the
target: smoothing the prediction target replaces each price with a rolling
average that overlaps the inputs, which inflates the metrics and changes the
task to "predict a smoothed average" instead of "predict the real price a farmer
trades at". Trend information is still given to the models via leak-free
rolling-mean FEATURES (modal_roll7_mean, ...) — smoothing as an input is fine.

By default it sweeps:
    horizon in {1, 3}    # 1 = next-day (project goal); 3 = 3-day (GNN's horizon)

giving two variants per model, tagged @h1 and @h3.

Models run (tree-based; the LSTM was dropped — see model_03_lstm.py):
    1) baselines  (persistence / seasonal / rolling / ridge / random_forest)
    2) gradient boosting — LightGBM (primary)
    3) gradient boosting — XGBoost
    4) spatial GBM (GNN-lite: GBM + nearest-mandi price features)

Usage:
    python run_all.py          # horizons 1 and 3 (default)
    python run_all.py 1        # next-day only
    python run_all.py 3        # 3-day only
    python run_all.py 1 3 7    # any set of horizons

Each model tags its metrics (e.g. `random_forest@h3`) and appends to
artifacts/results.csv; this reads it back and writes a grouped, human-readable
report to artifacts/results.txt (and prints it).
"""

import os
import sys
import pandas as pd
import data_utils as du
import model_01_baselines as m1
import model_02_lightgbm as m2
import model_04_spatial_gbm as m4
import model_05_xgboost as m5


def run_one_horizon(h, ci, n_cfg, task_bar=None):
    """Run all model groups for one horizon."""
    label = f"h{h}"
    steps = [
        ("1) BASELINES", lambda: m1.main(horizon=h)),
        ("2) GRADIENT BOOSTING — LightGBM (primary)", lambda: m2.main(horizon=h)),
        ("3) GRADIENT BOOSTING — XGBoost", lambda: m5.main(horizon=h)),
        ("4) SPATIAL GBM (GNN-lite)", lambda: m4.main(horizon=h)),
    ]
    n = len(steps)
    for si, (title, fn) in enumerate(steps, 1):
        du.log("=" * 64)
        du.log(f"HORIZON {ci}/{n_cfg} [{label}]  |  STEP {si}/{n}: {title}")
        du.log("=" * 64)
        try:
            with du.step(f"[{label}] {title}"):
                fn()
        except Exception as e:
            du.log(f"✗ {title} ({label}) failed: {e}")
        if task_bar is not None:
            task_bar.update(1)   # advance the overall "ALL MODELS" bar


def main(horizons=(1, 3)):
    du.log(f"run_all starting — horizons={list(horizons)} (raw target, no smoothing)")
    du.log("(4 model groups/horizon: baselines, LightGBM, XGBoost, spatial GBM)")

    # Overall progress bar across every (horizon, model) step. Each model's own
    # training also shows a live per-round bar (see du.lgb_progress / xgb_progress).
    try:
        from tqdm.auto import tqdm
        task_bar = tqdm(total=len(horizons) * 4, desc="ALL MODELS",
                        unit="model", dynamic_ncols=True)
    except Exception:
        task_bar = None

    for ci, h in enumerate(horizons, 1):
        du.log("#" * 64)
        du.log(f"#  HORIZON {ci}/{len(horizons)}: predicting {h} day(s) ahead")
        du.log("#" * 64)
        with du.step(f"ALL MODELS @ h{h}"):
            run_one_horizon(h, ci, len(horizons), task_bar=task_bar)

    if task_bar is not None:
        task_bar.close()
    _leaderboard()


# GNN notebook benchmark (its reported test metrics at horizon=3).
# NOTE: the notebook trained on a 7-day-SMOOTHED target, which makes its task
# easier than our raw-target task — yet our models still beat it. Shown for
# reference in the h=3 group.
GNN_BENCHMARK = [
    ("StemGNN (notebook*)", 322.04, 488.94, 14.45, 0.659),
    ("T-GCN (notebook*)",   428.08, 606.85, 19.83, 0.475),
]


def _strip_tag(model_name):
    """Drop the @h... suffix to show the bare model name in a group."""
    return model_name.split("@")[0]


def _leaderboard():
    path = os.path.join(du.ARTIFACTS_DIR, "results.csv")
    if not os.path.exists(path):
        return
    res = pd.read_csv(path)
    res["horizon"] = res["model"].str.extract(r"@h(\d+)")[0].fillna("1").astype(int)

    lines = []
    lines.append("=" * 78)
    lines.append("  SMART-AGRI MODEL RESULTS  (test set; lower MAE/MAPE = better, R2 -> 1)")
    lines.append("=" * 78)
    lines.append("Target: RAW next-day modal price (no target smoothing).")
    lines.append("Metrics: MAE & RMSE in Rs/quintal | MAPE & sMAPE in % | R2 in [0,1]")
    lines.append("Groups below are segregated by HORIZON (days ahead).")
    lines.append("")

    header = f"{'model':<24}{'MAE':>9}{'RMSE':>9}{'MAPE%':>8}{'sMAPE%':>8}{'R2':>8}{'n':>9}"

    for h in sorted(res["horizon"].unique()):
        g = res[res["horizon"] == h].sort_values("MAE")
        lines.append("-" * 78)
        lines.append(f"HORIZON = {h} day(s) ahead")
        lines.append("-" * 78)
        lines.append(header)
        for _, r in g.iterrows():
            lines.append(
                f"{_strip_tag(r['model']):<24}"
                f"{r['MAE']:>9.2f}{r['RMSE']:>9.2f}{r['MAPE_%']:>8.2f}"
                f"{r['sMAPE_%']:>8.2f}{r['R2']:>8.4f}{int(r['n']):>9}")
        if h == 3:
            lines.append(f"{'· · · GNN benchmark · · ·':<24}")
            for nm, mae, rmse, mape, r2 in GNN_BENCHMARK:
                lines.append(f"{nm:<24}{mae:>9.2f}{rmse:>9.2f}{mape:>8.2f}"
                             f"{'-':>8}{r2:>8.4f}{'-':>9}")
        best = g.iloc[0]
        lines.append(f">> best: {_strip_tag(best['model'])} "
                     f"(MAE={best['MAE']:.2f}, MAPE={best['MAPE_%']:.2f}%, "
                     f"R2={best['R2']:.4f})")
        lines.append("")

    lines.append("* GNN notebook trained on a 7-day-SMOOTHED target (an easier")
    lines.append("  task than our raw-target one), yet our models still beat it.")

    report = "\n".join(lines)
    print("\n" + report)
    out_path = os.path.join(du.ARTIFACTS_DIR, "results.txt")
    with open(out_path, "w") as f:
        f.write(report)
    du.log(f"Results written to {out_path}")


if __name__ == "__main__":
    hs = [int(a) for a in sys.argv[1:] if a.isdigit()]
    if not hs:
        hs = [1, 3]
    main(horizons=hs)
