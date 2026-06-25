from __future__ import annotations

from pathlib import Path
import math
import json
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =========================
# Config
# =========================

RUN_NAME = "audio_5fold_cv_enhanced_cnn_H_repeat3"

AUDIO_INDEX_PATH = Path("data/processed/mel_segments_index.csv")
FOLDS_PATH = Path("data/processed/fusion_folds.csv")

OUT_DIR = Path("models") / RUN_NAME

BATCH_SIZE = 16
NUM_EPOCHS = 8
LEARNING_RATE = 5e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

N_SPLITS = 5
GRAD_CLIP_MAX_NORM = 1.0


# =========================
# Dataset
# =========================

class MelSegmentDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        x = np.load(row["segment_path"]).astype(np.float32)  # [64, 256]

        # Per-segment normalization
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


# =========================
# Model: Audio H enhanced CNN
# Double convolutional blocks + Batch Normalization
# =========================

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

            nn.MaxPool2d(2),  # [16, 32, 128]

            # Block 2
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.MaxPool2d(2),  # [32, 16, 64]

            # Block 3
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.MaxPool2d(2),  # [64, 8, 32]

            # Block 4
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1)),  # [128, 1, 1]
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


# =========================
# Metrics / evaluation
# =========================

def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)

    if not np.all(np.isfinite(y_true)):
        raise ValueError("y_true contains NaN or infinite values.")

    if not np.all(np.isfinite(y_pred)):
        raise ValueError("y_pred contains NaN or infinite values.")

    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    return mae, rmse, r2


@torch.no_grad()
def predict_segments(model, loader):
    model.eval()
    rows = []

    for batch in loader:
        x = batch["x"].to(DEVICE)
        preds = model(x).detach().cpu().numpy()

        if not np.all(np.isfinite(preds)):
            raise ValueError("Model produced NaN or infinite predictions.")

        ys = batch["y"].cpu().numpy()
        pids = batch["participant_id"]
        seg_ids = batch["segment_id"]

        for pid, seg_id, y_true, y_pred in zip(pids, seg_ids, ys, preds):
            rows.append(
                {
                    "participant_id": str(pid),
                    "segment_id": str(seg_id),
                    "y_true": float(y_true),
                    "y_pred_audio": float(y_pred),
                }
            )

    return pd.DataFrame(rows)


def evaluate_participant_level(pred_df: pd.DataFrame):
    participant_df = (
        pred_df.groupby("participant_id", as_index=False)
        .agg(
            y_true=("y_true", "first"),
            y_pred_audio=("y_pred_audio", "mean"),
        )
    )

    mae, rmse, r2 = regression_metrics(
        participant_df["y_true"],
        participant_df["y_pred_audio"],
    )

    return participant_df, mae, rmse, r2


# =========================
# Training
# =========================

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

        if not torch.isfinite(loss):
            raise ValueError("Training loss became NaN or infinite.")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRAD_CLIP_MAX_NORM,
        )

        optimizer.step()

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_count += bs

    return total_loss / max(total_count, 1)


def make_loaders_for_fold(audio_df: pd.DataFrame, folds_df: pd.DataFrame, fold: int):
    val_participants = set(
        folds_df.loc[folds_df["fold"] == fold, "participant_id"].astype(str)
    )

    train_participants = set(
        folds_df.loc[folds_df["fold"] != fold, "participant_id"].astype(str)
    )

    train_df = audio_df[
        audio_df["participant_id"].astype(str).isin(train_participants)
    ].copy()

    val_df = audio_df[
        audio_df["participant_id"].astype(str).isin(val_participants)
    ].copy()

    train_ds = MelSegmentDataset(train_df)
    val_ds = MelSegmentDataset(val_df)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader, train_df, val_df


def load_model_state(model, path: Path):
    try:
        state_dict = torch.load(path, map_location=DEVICE, weights_only=True)
    except TypeError:
        state_dict = torch.load(path, map_location=DEVICE)

    model.load_state_dict(state_dict)


def train_fold(audio_df: pd.DataFrame, folds_df: pd.DataFrame, fold: int):
    fold_dir = OUT_DIR / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print(f"FOLD {fold}")
    print("=" * 60)

    train_loader, val_loader, train_df, val_df = make_loaders_for_fold(
        audio_df=audio_df,
        folds_df=folds_df,
        fold=fold,
    )

    print(f"Train segments: {len(train_df)}")
    print(f"Val segments: {len(val_df)}")
    print(f"Train participants: {train_df['participant_id'].nunique()}")
    print(f"Val participants: {val_df['participant_id'].nunique()}")

    model = SpeechCNNRegressor().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()

    best_dev_mae = float("inf")
    best_path = fold_dir / "best_model.pt"

    epoch_rows = []
    stopped_early_due_to_nan = False

    for epoch in range(1, NUM_EPOCHS + 1):
        try:
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion)

            val_segment_pred_df = predict_segments(model, val_loader)
            _, val_mae, val_rmse, val_r2 = evaluate_participant_level(
                val_segment_pred_df
            )

        except ValueError as e:
            print(f"[WARNING] Non-finite value detected at fold {fold}, epoch {epoch}.")
            print(f"[WARNING] {e}")
            print("[INFO] Stopping this fold and keeping the best checkpoint so far.")
            stopped_early_due_to_nan = True

            epoch_rows.append(
                {
                    "fold": int(fold),
                    "epoch": int(epoch),
                    "train_loss": np.nan,
                    "val_mae": np.nan,
                    "val_rmse": np.nan,
                    "val_r2": np.nan,
                    "stopped_early_due_to_nan": True,
                }
            )

            break

        print(
            f"Epoch {epoch}/{NUM_EPOCHS} | "
            f"train_loss={train_loss:.4f} | "
            f"val_mae={val_mae:.4f} | "
            f"val_rmse={val_rmse:.4f} | "
            f"val_r2={val_r2:.4f}"
        )

        epoch_rows.append(
            {
                "fold": int(fold),
                "epoch": int(epoch),
                "train_loss": float(train_loss),
                "val_mae": float(val_mae),
                "val_rmse": float(val_rmse),
                "val_r2": float(val_r2),
                "stopped_early_due_to_nan": False,
            }
        )

        # Same selection logic as the original audio runs:
        # best checkpoint selected by participant-level MAE.
        if val_mae < best_dev_mae:
            best_dev_mae = val_mae
            torch.save(model.state_dict(), best_path)
            print(f"[OK] Saved best model to {best_path}")

    if not best_path.exists():
        raise RuntimeError(
            f"No valid checkpoint was saved for fold {fold}. "
            "Try reducing LEARNING_RATE to 1e-4."
        )

    # Load best model for this fold
    load_model_state(model, best_path)

    val_segment_pred_df = predict_segments(model, val_loader)
    val_participant_df, val_mae, val_rmse, val_r2 = evaluate_participant_level(
        val_segment_pred_df
    )

    # Save fold outputs
    val_segment_pred_df.to_csv(fold_dir / "val_predictions_segments.csv", index=False)
    val_participant_df.to_csv(fold_dir / "val_predictions_participant.csv", index=False)
    pd.DataFrame(epoch_rows).to_csv(fold_dir / "epoch_metrics.csv", index=False)

    fold_metrics = {
        "fold": int(fold),
        "val_mae": float(val_mae),
        "val_rmse": float(val_rmse),
        "val_r2": float(val_r2),
        "train_segments": int(len(train_df)),
        "val_segments": int(len(val_df)),
        "train_participants": int(train_df["participant_id"].nunique()),
        "val_participants": int(val_df["participant_id"].nunique()),
        "stopped_early_due_to_nan": bool(stopped_early_due_to_nan),
    }

    with open(fold_dir / "fold_metrics.json", "w", encoding="utf-8") as f:
        json.dump(fold_metrics, f, indent=2)

    print("\n=== FINAL FOLD RESULTS ===")
    print(f"fold: {fold}")
    print(f"val_mae: {val_mae:.4f}")
    print(f"val_rmse: {val_rmse:.4f}")
    print(f"val_r2: {val_r2:.4f}")
    print(f"stopped_early_due_to_nan: {stopped_early_due_to_nan}")

    return fold_metrics, val_participant_df


# =========================
# Main
# =========================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {DEVICE}")
    print(f"RUN_NAME: {RUN_NAME}")
    print(f"BATCH_SIZE: {BATCH_SIZE}")
    print(f"NUM_EPOCHS: {NUM_EPOCHS}")
    print(f"LEARNING_RATE: {LEARNING_RATE}")
    print(f"GRAD_CLIP_MAX_NORM: {GRAD_CLIP_MAX_NORM}")

    audio_df = pd.read_csv(AUDIO_INDEX_PATH, dtype={"participant_id": str})
    folds_df = pd.read_csv(FOLDS_PATH, dtype={"participant_id": str})

    # Keep only labeled train/dev audio rows whose participants are in fusion folds
    fold_participants = set(folds_df["participant_id"].astype(str))

    audio_df = audio_df[
        audio_df["participant_id"].astype(str).isin(fold_participants)
    ].copy()

    audio_df = audio_df.dropna(subset=["phq8"]).copy()

    print("\n=== Loaded data ===")
    print(f"Audio rows/segments: {len(audio_df)}")
    print(f"Audio participants: {audio_df['participant_id'].nunique()}")
    print(f"Fold participants: {folds_df['participant_id'].nunique()}")

    all_fold_metrics = []
    all_val_predictions = []

    for fold in range(N_SPLITS):
        fold_metrics, val_participant_df = train_fold(
            audio_df=audio_df,
            folds_df=folds_df,
            fold=fold,
        )

        all_fold_metrics.append(fold_metrics)

        val_participant_df = val_participant_df.copy()
        val_participant_df["fold"] = int(fold)
        all_val_predictions.append(val_participant_df)

    metrics_df = pd.DataFrame(all_fold_metrics)
    predictions_df = pd.concat(all_val_predictions, ignore_index=True)

    metrics_out = OUT_DIR / "cv_metrics_by_fold.csv"
    predictions_out = OUT_DIR / "cv_val_predictions_audio.csv"

    metrics_df.to_csv(metrics_out, index=False)
    predictions_df.to_csv(predictions_out, index=False)

    print("\n" + "=" * 60)
    print("=== AUDIO H ENHANCED CNN CV SUMMARY ===")
    print("=" * 60)

    print("\nMetrics by fold:")
    print(
        metrics_df[
            ["fold", "val_mae", "val_rmse", "val_r2", "stopped_early_due_to_nan"]
        ]
    )

    summary = {
        "mae_mean": float(metrics_df["val_mae"].mean()),
        "mae_std": float(metrics_df["val_mae"].std()),
        "rmse_mean": float(metrics_df["val_rmse"].mean()),
        "rmse_std": float(metrics_df["val_rmse"].std()),
        "r2_mean": float(metrics_df["val_r2"].mean()),
        "r2_std": float(metrics_df["val_r2"].std()),
        "num_folds_stopped_early_due_to_nan": int(
            metrics_df["stopped_early_due_to_nan"].sum()
        ),
    }

    print("\nMean ± std:")
    print(f"MAE:  {summary['mae_mean']:.4f} ± {summary['mae_std']:.4f}")
    print(f"RMSE: {summary['rmse_mean']:.4f} ± {summary['rmse_std']:.4f}")
    print(f"R²:   {summary['r2_mean']:.4f} ± {summary['r2_std']:.4f}")
    print(
        "Folds stopped early due to NaN: "
        f"{summary['num_folds_stopped_early_due_to_nan']}"
    )

    with open(OUT_DIR / "cv_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[OK] Wrote fold metrics: {metrics_out}")
    print(f"[OK] Wrote OOF audio predictions: {predictions_out}")


if __name__ == "__main__":
    main()