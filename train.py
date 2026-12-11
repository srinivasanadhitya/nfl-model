"""Step 3: train and evaluate with walk-forward validation.

For each test season S (2018, 2019, ...): train on every season BEFORE S,
predict season S, move on. That mimics real use: you only ever know the past.
A random train/test split would let the model train on games from after the
ones it is tested on, which inflates results.

Run:  python train.py
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from features import FEATURES, build_features, load_games
from model import MLP, LogisticModel

RESULTS = Path(__file__).parent / "results"


def standardize(train_x: np.ndarray, test_x: np.ndarray):
    """Rescale each feature to mean 0, std 1 using TRAINING statistics only.
    (Using the test set's mean/std would be another small leak.)"""
    mean, std = train_x.mean(axis=0), train_x.std(axis=0) + 1e-8
    return (train_x - mean) / std, (test_x - mean) / std


def fit(model, x, y, epochs, lr, weight_decay, batch_size=64):
    """The standard PyTorch training loop."""
    data = TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    loader = DataLoader(data, batch_size=batch_size, shuffle=True)
    loss_fn = nn.BCEWithLogitsLoss()  # binary cross-entropy on logits
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()                 # clear old gradients
            loss = loss_fn(model(xb), yb)   # how wrong are we on this batch?
            loss.backward()                 # compute gradients (backpropagation)
            opt.step()                      # nudge the weights downhill
    return model


def predict_proba(model, x) -> np.ndarray:
    model.eval()  # turns dropout off
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(x, dtype=torch.float32))).numpy()


def walk_forward(df, test_start, epochs, lr, weight_decay, seed):
    folds = []
    for season in range(test_start, int(df["season"].max()) + 1):
        train, test = df[df["season"] < season], df[df["season"] == season]
        x_train, x_test = standardize(train[FEATURES].to_numpy(float), test[FEATURES].to_numpy(float))
        y_train = train["home_won"].to_numpy()

        out = test[["game_id", "season", "week", "home_won"]].copy()

        # Reference: scikit-learn's logistic regression (should roughly match our PyTorch one)
        sk = LogisticRegression(max_iter=1000).fit(x_train, y_train)
        out["sklearn_logreg"] = sk.predict_proba(x_test)[:, 1]

        torch.manual_seed(seed)
        m = fit(LogisticModel(len(FEATURES)), x_train, y_train, epochs, lr, weight_decay)
        out["torch_logreg"] = predict_proba(m, x_test)

        torch.manual_seed(seed)
        m = fit(MLP(len(FEATURES)), x_train, y_train, epochs, lr, weight_decay)
        out["torch_mlp"] = predict_proba(m, x_test)

        # Simple baselines (no learning)
        out["base_home_always"] = 1
        out["base_better_record"] = (test["home_win_pct"] >= test["away_win_pct"]).astype(int)
        # Betting market benchmark: spread_line > 0 means the home team was favored.
        out["market_spread"] = np.where(test["spread_line"].isna(), np.nan, (test["spread_line"] >= 0).astype(float))
        folds.append(out)
    return pd.concat(folds, ignore_index=True)


def summarize(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    prob_models = ["sklearn_logreg", "torch_logreg", "torch_mlp"]
    hard_models = ["base_home_always", "base_better_record", "market_spread"]
    y_all = preds["home_won"]
    for name in hard_models + prob_models:
        mask = preds[name].notna()
        y, p = y_all[mask], preds.loc[mask, name]
        guess = (p >= 0.5) if name in prob_models else (p >= 1)
        acc = (guess.astype(int) == y).mean()
        rows.append({
            "method": name,
            "accuracy": acc,
            "+/-": np.sqrt(acc * (1 - acc) / len(y)),  # one standard error: how much luck alone can move it
            "log_loss": log_loss(y, p.clip(1e-6, 1 - 1e-6)) if name in prob_models else np.nan,
            "games": len(y),
        })
    return pd.DataFrame(rows)


def calibration_plot(preds: pd.DataFrame, path: Path):
    """If the model says 70%, does the home team win ~70% of those games?"""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="perfectly calibrated")
    bins = np.linspace(0.2, 0.9, 8)
    for name in ["torch_logreg", "torch_mlp"]:
        grp = preds.groupby(pd.cut(preds[name], bins), observed=True)
        stats = grp.agg(pred=(name, "mean"), actual=("home_won", "mean"), n=("home_won", "size"))
        stats = stats[stats["n"] >= 20]
        ax.plot(stats["pred"], stats["actual"], "o-", label=name)
    ax.set_xlabel("predicted probability home team wins")
    ax.set_ylabel("actual home win rate")
    ax.set_title("Calibration (bins with 20+ games)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=2012, help="first season of data")
    ap.add_argument("--last", type=int, default=2025, help="last season of data")
    ap.add_argument("--test-start", type=int, default=2018, help="first season to use as a test fold")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print("Loading data and building features...")
    df = build_features(load_games(args.first, args.last))
    print(f"{len(df)} games, {df['season'].nunique()} seasons, {len(FEATURES)} features")

    preds = walk_forward(df, args.test_start, args.epochs, args.lr, args.weight_decay, args.seed)
    summary = summarize(preds)

    RESULTS.mkdir(exist_ok=True)
    preds.to_csv(RESULTS / "predictions.csv", index=False)
    summary.to_csv(RESULTS / "summary.csv", index=False)
    calibration_plot(preds, RESULTS / "calibration.png")

    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print(f"\nWalk-forward results, test seasons {args.test_start}-{args.last}:")
    print(summary.to_string(index=False))

    per_season = preds.groupby("season").apply(
        lambda d: pd.Series({
            "home_always": d["base_home_always"].eq(d["home_won"]).mean(),
            "better_record": d["base_better_record"].eq(d["home_won"]).mean(),
            "torch_logreg": ((d["torch_logreg"] >= 0.5).astype(int) == d["home_won"]).mean(),
            "torch_mlp": ((d["torch_mlp"] >= 0.5).astype(int) == d["home_won"]).mean(),
        }),
        include_groups=False,
    )
    print("\nAccuracy by season:")
    print(per_season.to_string())
    per_season.to_csv(RESULTS / "per_season.csv")


if __name__ == "__main__":
    main()