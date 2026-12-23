"""Baseline remaining-useful-life (RUL) model for NASA C-MAPSS turbofan data.

Predicts how many flight cycles an engine has left before failure.
Demonstration only, on simulated data. Not for use on real aircraft.

Usage:  python src/train_rul.py [FD001|FD002|FD003|FD004]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit

DATA = Path(__file__).resolve().parent.parent / "data"
RUL_CAP = 125      # standard practice: early life is treated as healthy
WINDOW = 10        # rolling window (cycles) for trend features
RANDOM_STATE = 42

COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]


def load(name: str, kind: str) -> pd.DataFrame:
    df = pd.read_csv(DATA / f"{kind}_{name}.txt", sep=r"\s+", header=None)
    df = df.iloc[:, :26]
    df.columns = COLS
    return df


def add_features(df: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
    """Raw sensors plus rolling mean and std per engine (captures degradation trend)."""
    df = df.sort_values(["unit", "cycle"]).copy()
    grouped = df.groupby("unit")[sensors]
    roll_mean = grouped.rolling(WINDOW, min_periods=1).mean().reset_index(level=0, drop=True)
    roll_std = grouped.rolling(WINDOW, min_periods=1).std().fillna(0).reset_index(level=0, drop=True)
    roll_mean.columns = [f"{s}_mean" for s in sensors]
    roll_std.columns = [f"{s}_std" for s in sensors]
    return pd.concat([df, roll_mean, roll_std], axis=1)


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Competition score: late predictions (over-estimating life) are penalised more."""
    d = y_pred - y_true
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def main(name: str = "FD001") -> None:
    train_raw = load(name, "train")
    test_raw = load(name, "test")
    truth = pd.read_csv(DATA / f"RUL_{name}.txt", header=None).iloc[:, 0].to_numpy()

    # Drop sensors that never change in this subset (no information)
    sensors = [c for c in COLS[5:] if train_raw[c].std() > 1e-6]

    # Training target: RUL = last cycle - current cycle, capped
    train_raw["RUL"] = train_raw.groupby("unit")["cycle"].transform("max") - train_raw["cycle"]
    train_raw["RUL"] = train_raw["RUL"].clip(upper=RUL_CAP)

    train = add_features(train_raw, sensors)
    features = [c for c in train.columns if c not in ("unit", "RUL")]

    # 1) Validation: hold out 20% of training engines (grouped, so no engine leaks)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    tr_idx, va_idx = next(splitter.split(train, groups=train["unit"]))
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=RANDOM_STATE)
    model.fit(train.iloc[tr_idx][features], train.iloc[tr_idx]["RUL"])
    va = train.iloc[va_idx]
    val_pred = model.predict(va[features])
    val_rmse = np.sqrt(np.mean((val_pred - va["RUL"]) ** 2))

    # 2) Final model on all training engines, scored on the official test set
    model.fit(train[features], train["RUL"])
    test = add_features(test_raw, sensors)
    last = test.groupby("unit").tail(1).sort_values("unit")  # one prediction per engine
    pred = np.clip(model.predict(last[features]), 0, RUL_CAP)
    true = np.minimum(truth, RUL_CAP)
    test_rmse = np.sqrt(np.mean((pred - true) ** 2))
    baseline_rmse = np.sqrt(np.mean((true - true.mean()) ** 2))

    print(f"Dataset {name}: {train['unit'].nunique()} training engines, {len(truth)} test engines")
    print(f"Sensors used: {len(sensors)}, features: {len(features)}")
    print(f"Validation RMSE (held-out training engines): {val_rmse:.1f} cycles")
    print(f"Test RMSE (official test set):               {test_rmse:.1f} cycles")
    print(f"Test NASA score (lower is better):           {nasa_score(true, pred):,.0f}")
    print(f"Naive baseline RMSE (always guess the average): {baseline_rmse:.1f} cycles")

    out = pd.DataFrame({"engine": last["unit"].to_numpy(), "true_RUL": true, "predicted_RUL": pred.round(1)})
    out_path = DATA.parent / f"predictions_{name}.csv"
    out.to_csv(out_path, index=False)
    print(f"Saved per-engine predictions to {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "FD001")
