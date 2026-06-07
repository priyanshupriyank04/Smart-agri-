"""
model_03_lstm.py  --  RETIRED / NOT part of the standard pipeline
------------------------------------------------------------------
Per-mandi LSTM sequence model (PyTorch) over a lookback window of
[modal, max, min + weather].

This model has been DROPPED from run_all.py: the tree models (LightGBM,
spatial GBM, random forest) train far faster and clearly beat it, and the
LSTM was unreliable across environments. The file is kept only for reference
/ manual experimentation — it is NOT imported by run_all.py and is not part of
the reported results.

To run it manually anyway (requires `pip install torch`):
    python model_03_lstm.py [horizon]
    python model_03_lstm.py 3          # 3-day-ahead
"""

import os
import sys
import numpy as np
import pandas as pd
import data_utils as du

LOOKBACK = 30
SEQ_FEATURES = ["modal_price", "max_price", "min_price",
                "t2m", "d2m", "tp", "wind_speed"]


def build_windows(df, feat_cols, lookback, train_end, val_end, horizon=1):
    Xtr, ytr, Xte, yte = [], [], [], []
    te, ve = pd.Timestamp(train_end), pd.Timestamp(val_end)
    groups = df.groupby(du.SERIES_KEY, sort=False)
    for _, g in du.pbar(groups, desc="building windows", total=groups.ngroups):
        g = g.sort_values("date")
        if len(g) < lookback + horizon + 1:
            continue
        arr = pd.DataFrame(
            g[feat_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        ).ffill().bfill().fillna(0.0).to_numpy()
        modal = g["modal_price"].to_numpy(float)
        dts = g["date"].to_numpy()
        for i in range(lookback, len(g) - horizon):
            target = modal[i + horizon]    # `horizon` days ahead
            if np.isnan(target):
                continue
            window = arr[i - lookback:i]
            tdate = dts[i + horizon]
            if tdate > np.datetime64(ve):
                Xte.append(window); yte.append(target)
            elif tdate <= np.datetime64(te):
                Xtr.append(window); ytr.append(target)
            # validation slice skipped for brevity
    return (np.array(Xtr, np.float32), np.array(ytr, np.float32),
            np.array(Xte, np.float32), np.array(yte, np.float32))


def main(nrows=None, epochs=5, horizon=du.HORIZON):
    tag = f"@h{horizon}"
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except Exception:
        print("PyTorch not installed. `pip install torch` to enable the LSTM.")
        print("Skipping LSTM experiment.")
        return None

    with du.step(f"Load + merge CSVs (h={horizon})"):
        df = du.load_merged(nrows=nrows)
    feat_cols = [c for c in SEQ_FEATURES if c in df.columns]
    du.log(f"Building {LOOKBACK}-day lookback windows (bar below: one tick / mandi) ...")
    with du.step("Build sliding windows"):
        Xtr, ytr, Xte, yte = build_windows(df, feat_cols, LOOKBACK,
                                           du.TRAIN_END, du.VAL_END,
                                           horizon=horizon)
    if len(Xtr) == 0 or len(Xte) == 0:
        du.log("Not enough sequence data; try more rows.")
        return None
    du.log(f"train windows={len(Xtr):,} test windows={len(Xte):,} dim={Xtr.shape[-1]}")

    with du.step("Normalise (z-score, train stats)"):
        mu = Xtr.reshape(-1, Xtr.shape[-1]).mean(0)
        sd = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
        # in-place to avoid doubling memory on these large arrays
        Xtr -= mu; Xtr /= sd
        Xte -= mu; Xte /= sd
        ymu, ysd = ytr.mean(), ytr.std() + 1e-6
        ytr_n = (ytr - ymu) / ysd

    # Device: prefer CUDA, then Apple-Silicon MPS (big speedup on Macs), else CPU.
    if torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    class LSTMReg(nn.Module):
        def __init__(self, in_dim, hidden=48, layers=1):
            super().__init__()
            self.lstm = nn.LSTM(in_dim, hidden, layers, batch_first=True)
            self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(),
                                      nn.Linear(32, 1))

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :]).squeeze(-1)

    model = LSTMReg(Xtr.shape[-1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.L1Loss()
    # tensors built once; large batch keeps the GPU/accelerator busy and cuts
    # Python overhead. pin_memory only helps for CUDA.
    ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr_n))
    dl = DataLoader(ds, batch_size=1024, shuffle=True,
                    pin_memory=(device == "cuda"))

    du.log(f"Training LSTM on {device.upper()}: {epochs} epochs, "
           f"{len(dl)} batches/epoch ({len(ds):,} windows) ...")
    import time as _time
    t_train = _time.time()
    for ep in range(epochs):
        ep_t = _time.time()
        model.train(); tot = 0.0; nb = 0
        bar = du.pbar(dl, desc=f"epoch {ep+1}/{epochs}", total=len(dl))
        for xb, yb in bar:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward(); opt.step()
            # accumulate on-device; avoid a per-batch .item() sync (slow on MPS)
            tot += float(loss.detach()); nb += 1
        ep_dur = _time.time() - ep_t
        eta = ep_dur * (epochs - ep - 1)
        du.log(f"  epoch {ep+1}/{epochs}  train_L1(norm)={tot/max(nb,1):.4f}  "
               f"({du._fmt(ep_dur)}/epoch, ETA {du._fmt(eta)})")
    du.log(f"LSTM training done in {du._fmt(_time.time() - t_train)}")

    with du.step("Evaluate on test (batched)"):
        model.eval()
        preds = []
        with torch.no_grad():
            # batch the test pass so we never push all 100k+ windows at once
            Xte_t = torch.from_numpy(Xte)
            for i in range(0, len(Xte_t), 4096):
                xb = Xte_t[i:i + 4096].to(device, non_blocking=True)
                preds.append(model(xb).cpu().numpy())
        pred = np.concatenate(preds) * ysd + ymu
    m = du.evaluate(yte, pred, f"lstm{tag}")
    du.print_metrics(m); du.append_results(m)

    try:
        suffix = "" if horizon == 1 else f"_h{horizon}"
        torch.save({"state_dict": model.state_dict(), "mu": mu, "sd": sd,
                    "ymu": ymu, "ysd": ysd, "feat_cols": feat_cols,
                    "lookback": LOOKBACK, "horizon": horizon},
                   os.path.join(du.ARTIFACTS_DIR, f"model_lstm{suffix}.pt"))
    except Exception as e:
        print(f"(model not persisted: {e})")
    return m


if __name__ == "__main__":
    # usage: python model_03_lstm.py [horizon]
    h = int(sys.argv[1]) if len(sys.argv) > 1 else du.HORIZON
    main(horizon=h)
