from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# =========================
# Config
# =========================

RUN_NAME = "final_audio_only_cnn_A"

AUDIO_INDEX_PATH = Path("data/processed/mel_segments_index.csv")

OUT_DIR = Path("models") / RUN_NAME
OUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
NUM_EPOCHS = 8
LEARNING_RATE = 5e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================
# Dataset
# =========================

class MelSegmentDataset(Dataset):
    def __init__(self, df: pd.DataFrame, has_labels: bool):
        self.df = df.reset_index(drop=True)
        self.has_labels = has_labels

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

        item = {
            "x": torch.tensor(x, dtype=torch.float32),
            "participant_id": str(row["participant_id"]),
            "segment_id": str(row["segment_id"]),
        }

        if self.has_labels:
            item["y"] = torch.tensor(float(row["phq8"]), dtype=torch.float32)

        return item


# =========================
# Model: Audio A baseline CNN
# =========================

class SpeechCNNRegressor(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),   # [16, 32, 128]

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),   # [32, 16, 64]

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),   # [64, 8, 32]

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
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

        pids = batch["participant_id"]
        seg_ids = batch["segment_id"]

        for pid, seg_id, pred in zip(pids, seg_ids, preds):
            rows.append(
                {
                    "participant_id": str(pid),
                    "segment_id": str(seg_id),
                    "phq8_pred_audio": float(pred),
                }
            )

    return pd.DataFrame(rows)


def aggregate_test_predictions(segment_pred_df: pd.DataFrame):
    participant_df = (
        segment_pred_df
        .groupby("participant_id", as_index=False)
        .agg(
            phq8_pred_audio=("phq8_pred_audio", "mean"),
            n_segments=("segment_id", "count"),
        )
    )

    return participant_df


# =========================
# Main
# =========================

def main():
    print(f"RUN_NAME: {RUN_NAME}")
    print(f"Using device: {DEVICE}")
    print(f"BATCH_SIZE: {BATCH_SIZE}")
    print(f"NUM_EPOCHS: {NUM_EPOCHS}")
    print(f"LEARNING_RATE: {LEARNING_RATE}")
    print(f"AUDIO_INDEX_PATH: {AUDIO_INDEX_PATH}")

    audio_df = pd.read_csv(AUDIO_INDEX_PATH, dtype={"participant_id": str})

    print("\n=== Loaded audio index ===")
    print(f"Rows/segments: {len(audio_df)}")
    print(f"Participants: {audio_df['participant_id'].nunique()}")
    print("\nSplit counts:")
    print(audio_df["split"].value_counts(dropna=False))

    # Labeled data: train/dev rows with phq8 available
    labeled_df = audio_df[
        audio_df["phq8"].notna()
    ].copy()

    # Test data: split == test, phq8 missing
    test_df = audio_df[
        audio_df["split"].astype(str).str.lower().eq("test")
    ].copy()

    if len(labeled_df) == 0:
        raise ValueError("No labeled rows found. Cannot train final model.")

    if len(test_df) == 0:
        raise ValueError("No test rows found. Cannot generate test predictions.")

    print("\n=== Final training data ===")
    print(f"Labeled segments: {len(labeled_df)}")
    print(f"Labeled participants: {labeled_df['participant_id'].nunique()}")

    print("\n=== Test data ===")
    print(f"Test segments: {len(test_df)}")
    print(f"Test participants: {test_df['participant_id'].nunique()}")

    train_ds = MelSegmentDataset(labeled_df, has_labels=True)
    test_ds = MelSegmentDataset(test_df, has_labels=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    model = SpeechCNNRegressor().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()

    epoch_rows = []

    print("\n" + "=" * 60)
    print("=== FINAL AUDIO TRAINING ===")
    print("=" * 60)

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion)

        print(
            f"Epoch {epoch}/{NUM_EPOCHS} | "
            f"train_loss={train_loss:.4f}"
        )

        epoch_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
            }
        )

    final_model_path = OUT_DIR / "final_audio_model.pt"
    torch.save(model.state_dict(), final_model_path)

    pd.DataFrame(epoch_rows).to_csv(
        OUT_DIR / "final_training_loss.csv",
        index=False,
    )

    print(f"\n[OK] Saved final model: {final_model_path}")

    print("\n" + "=" * 60)
    print("=== TEST PREDICTION ===")
    print("=" * 60)

    test_segment_pred_df = predict_segments(model, test_loader)
    test_participant_pred_df = aggregate_test_predictions(test_segment_pred_df)

    segment_out = OUT_DIR / "test_predictions_segments.csv"
    participant_out = OUT_DIR / "test_predictions_participant.csv"

    test_segment_pred_df.to_csv(segment_out, index=False)
    test_participant_pred_df.to_csv(participant_out, index=False)

    print(f"[OK] Wrote segment-level test predictions: {segment_out}")
    print(f"[OK] Wrote participant-level test predictions: {participant_out}")

    summary = {
        "run_name": RUN_NAME,
        "model": "audio_only_cnn_A",
        "batch_size": BATCH_SIZE,
        "num_epochs": NUM_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "device": DEVICE,
        "labeled_segments": int(len(labeled_df)),
        "labeled_participants": int(labeled_df["participant_id"].nunique()),
        "test_segments": int(len(test_df)),
        "test_participants": int(test_df["participant_id"].nunique()),
        "final_model_path": str(final_model_path),
        "test_segment_predictions": str(segment_out),
        "test_participant_predictions": str(participant_out),
    }

    with open(OUT_DIR / "final_audio_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("=== FINAL AUDIO SUMMARY ===")
    print("=" * 60)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()