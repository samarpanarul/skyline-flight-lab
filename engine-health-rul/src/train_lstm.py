"""LSTM remaining-useful-life (RUL) model for NASA C-MAPSS turbofan data.

Same data, target, split and scoring as train_rul.py, so the two are directly comparable.
Demonstration only, on simulated data. Not for use on real aircraft.

Usage:  python src/train_lstm.py [FD001|FD002|FD003|FD004]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_rul import COLS, DATA, RANDOM_STATE, RUL_CAP, load, nasa_score  # noqa: E402

SEQ_LEN = 30       # cycles of history the LSTM sees
EPOCHS = 30
BATCH = 256
HIDDEN = 64

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


def make_windows(df: pd.DataFrame, sensors: list[str], with_target: bool):
    """Build fixed-length windows per engine (front-padded by repeating the first row)."""
    X, y, ids = [], [], []
    for unit, g in df.sort_values(["unit", "cycle"]).groupby("unit"):
        vals = g[sensors].to_numpy(dtype=np.float32)
        rul = g["RUL"].to_numpy(dtype=np.float32) if with_target else None
        # Always pad SEQ_LEN-1 copies of the first row, so every window has length SEQ_LEN
        pad = np.repeat(vals[:1], SEQ_LEN - 1, axis=0)
        padded = np.vstack([pad, vals])
        if with_target:
            # every cycle of training engines gives one window ending at that cycle
            for end in range(len(vals)):
                X.append(padded[end:end + SEQ_LEN])
                y.append(rul[end])
        else:
            # test: only the last cycle of each engine
            X.append(padded[-SEQ_LEN:])
            ids.append(unit)
    if with_target:
        return np.stack(X), np.array(y, dtype=np.float32)
    return np.stack(X), np.array(ids)


class RULNet(nn.Module):
    def __init__(self, n_in: int):
        super().__init__()
        self.lstm = nn.LSTM(n_in, HIDDEN, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(HIDDEN, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def fit(X: np.ndarray, y: np.ndarray) -> RULNet:
    net = RULNet(X.shape[2])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    Xt, yt = torch.tensor(X), torch.tensor(y / RUL_CAP)  # scale target to 0..1
    n = len(Xt)
    for epoch in range(EPOCHS):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(net(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
    return net


def predict(net: RULNet, X: np.ndarray) -> np.ndarray:
    net.eval()
    with torch.no_grad():
        p = net(torch.tensor(X)).numpy() * RUL_CAP
    return np.clip(p, 0, RUL_CAP)


def main(name: str = "FD001") -> None:
    train_raw = load(name, "train")
    test_raw = load(name, "test")
    truth = pd.read_csv(DATA / f"RUL_{name}.txt", header=None).iloc[:, 0].to_numpy()

    sensors = [c for c in COLS[5:] if train_raw[c].std() > 1e-6]
    train_raw["RUL"] = (train_raw.groupby("unit")["cycle"].transform("max") - train_raw["cycle"]).clip(upper=RUL_CAP)

    # Normalise sensors using training statistics only
    mu, sd = train_raw[sensors].mean(), train_raw[sensors].std()
    train_raw[sensors] = (train_raw[sensors] - mu) / sd
    test_raw[sensors] = (test_raw[sensors] - mu) / sd

    # 1) Validation: hold out 20% of training engines
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    tr_idx, va_idx = next(splitter.split(train_raw, groups=train_raw["unit"]))
    tr_df, va_df = train_raw.iloc[tr_idx], train_raw.iloc[va_idx]
    Xtr, ytr = make_windows(tr_df, sensors, with_target=True)
    Xva, yva = make_windows(va_df, sensors, with_target=True)
    net = fit(Xtr, ytr)
    val_rmse = np.sqrt(np.mean((predict(net, Xva) - yva) ** 2))

    # 2) Final model on all training engines, scored on the official test set
    X_all, y_all = make_windows(train_raw, sensors, with_target=True)
    net = fit(X_all, y_all)
    X_test, ids = make_windows(test_raw, sensors, with_target=False)
    pred = predict(net, X_test)
    true = np.minimum(truth, RUL_CAP)
    test_rmse = np.sqrt(np.mean((pred - true) ** 2))

    print(f"LSTM on {name}: {train_raw['unit'].nunique()} training engines, {len(truth)} test engines")
    print(f"Window: {SEQ_LEN} cycles, sensors: {len(sensors)}, epochs: {EPOCHS}")
    print(f"Validation RMSE (held-out training engines): {val_rmse:.1f} cycles")
    print(f"Test RMSE (official test set):               {test_rmse:.1f} cycles")
    print(f"Test NASA score (lower is better):           {nasa_score(true, pred):,.0f}")

    out = pd.DataFrame({"engine": ids, "true_RUL": true, "predicted_RUL": pred.round(1)})
    out_path = DATA.parent / f"predictions_lstm_{name}.csv"
    out.to_csv(out_path, index=False)
    print(f"Saved per-engine predictions to {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "FD001")
