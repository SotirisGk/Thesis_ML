from __future__ import annotations

from pathlib import Path
import math
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RUN_NAME = "audio_run_H_repeat3"

BATCH_SIZE = 16
NUM_EPOCHS = 8
LEARNING_RATE = 5e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class MelSegmentDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        x = np.load(row["segment_path"]).astype(np.float32)   # shape: [64, 256]

        # simple per-segment normalization
        x_mean = x.mean()
        x_std = x.std()
        if x_std < 1e-6:
            x_std = 1e-6
        x = (x - x_mean) / x_std

        x = np.expand_dims(x, axis=0)  # [1, 64, 256]

        y = np.float32(row["phq8"])

        return {
            "x": torch.tensor(x, dtype=torch.float32),
            "y": torch.tensor(y, dtype=torch.float32),
            "participant_id": str(row["participant_id"]),
            "segment_id": str(row["segment_id"]),
        }


class SpeechCNNRegressor(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),

            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),

            nn.MaxPool2d(2),   # -> [16, 32, 128]

            # Block 2
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.MaxPool2d(2),   # -> [32, 16, 64]

            # Block 3
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.MaxPool2d(2),   # -> [64, 8, 32]

            # Block 4
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1)),   # -> [128, 1, 1]
        )

        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.regressor(x)
        return x.squeeze(1)


def create_loaders(index_path: str):
    df = pd.read_csv(index_path, dtype={"participant_id": str})

    # keep only labeled splits
    df = df[df["split"].isin(["train", "dev"])].copy()
    df = df.dropna(subset=["phq8"])

    train_df = df[df["split"] == "train"].copy()
    dev_df = df[df["split"] == "dev"].copy()

    print(f"Train segments: {len(train_df)}")
    print(f"Dev segments: {len(dev_df)}")
    print(f"Train participants: {train_df['participant_id'].nunique()}")
    print(f"Dev participants: {dev_df['participant_id'].nunique()}")

    train_ds = MelSegmentDataset(train_df)
    dev_ds = MelSegmentDataset(dev_df)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    dev_loader = DataLoader(
        dev_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, dev_loader, train_df, dev_df


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    total_count = 0

    for batch in loader:
        x = batch["x"].to(DEVICE)
        y = batch["y"].to(DEVICE)

        optimizer.zero_grad()
        preds = model(x)
        loss = criterion(preds, y)
        loss.backward()
        optimizer.step()

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_count += bs

    return total_loss / max(total_count, 1)


@torch.no_grad()
def predict_segments(model, loader):
    model.eval()

    rows = []

    for batch in loader:
        x = batch["x"].to(DEVICE)
        preds = model(x).detach().cpu().numpy()

        ys = batch["y"].cpu().numpy()
        pids = batch["participant_id"]
        seg_ids = batch["segment_id"]

        for pid, seg_id, y_true, y_pred in zip(pids, seg_ids, ys, preds):
            rows.append(
                {
                    "participant_id": str(pid),
                    "segment_id": str(seg_id),
                    "y_true": float(y_true),
                    "y_pred": float(y_pred),
                }
            )

    return pd.DataFrame(rows)


def regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2


def evaluate_participant_level(pred_df: pd.DataFrame):
    agg = (
        pred_df.groupby("participant_id", as_index=False)
        .agg(
            y_true=("y_true", "first"),
            y_pred=("y_pred", "mean"),
        )
    )

    mae, rmse, r2 = regression_metrics(agg["y_true"], agg["y_pred"])
    return agg, mae, rmse, r2


def main():
    index_path = "data/processed/mel_segments_index.csv"
    model_dir = Path("models") / RUN_NAME
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {DEVICE}")
    print(f"RUN_NAME: {RUN_NAME}")
    print(f"BATCH_SIZE: {BATCH_SIZE}")
    print(f"NUM_EPOCHS: {NUM_EPOCHS}")
    print(f"LEARNING_RATE: {LEARNING_RATE}")

    train_loader, dev_loader, train_df, dev_df = create_loaders(index_path)

    model = SpeechCNNRegressor().to(DEVICE)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )
    criterion = nn.MSELoss()

    best_dev_mae = float("inf")
    best_path = model_dir / "best_model.pt"

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion)

        dev_pred_df = predict_segments(model, dev_loader)
        _, dev_mae, dev_rmse, dev_r2 = evaluate_participant_level(dev_pred_df)

        print(
            f"Epoch {epoch}/{NUM_EPOCHS} | "
            f"train_loss={train_loss:.4f} | "
            f"dev_mae={dev_mae:.4f} | "
            f"dev_rmse={dev_rmse:.4f} | "
            f"dev_r2={dev_r2:.4f}"
        )

        if dev_mae < best_dev_mae:
            best_dev_mae = dev_mae
            torch.save(model.state_dict(), best_path)
            print(f"[OK] Saved best model to {best_path}")

    # final evaluation with best model
    model.load_state_dict(torch.load(best_path, map_location=DEVICE))

    dev_pred_df = predict_segments(model, dev_loader)
    dev_participant_df, dev_mae, dev_rmse, dev_r2 = evaluate_participant_level(dev_pred_df)

    pred_out = model_dir / "dev_predictions_participant.csv"
    dev_participant_df.to_csv(pred_out, index=False)

    print("\n=== FINAL DEV RESULTS (participant-level) ===")
    print(f"dev_mae: {dev_mae:.4f}")
    print(f"dev_rmse: {dev_rmse:.4f}")
    print(f"dev_r2: {dev_r2:.4f}")
    print(f"[OK] Wrote predictions: {pred_out}")


if __name__ == "__main__":
    main()