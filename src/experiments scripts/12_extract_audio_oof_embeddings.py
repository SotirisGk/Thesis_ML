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

RUN_NAME = "audio_oof_embeddings_cnn_A"

AUDIO_INDEX_PATH = Path("data/processed/mel_segments_index.csv")
FOLDS_PATH = Path("data/processed/fusion_folds.csv")

AUDIO_MODEL_ROOT = Path("models/audio_5fold_cv_baseline_cnn_A")
OUT_DIR = Path("models/feature_fusion")

OUT_PATH = OUT_DIR / "audio_oof_embeddings.csv"

BATCH_SIZE = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_SPLITS = 5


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

        return {
            "x": torch.tensor(x, dtype=torch.float32),
            "participant_id": str(row["participant_id"]),
            "segment_id": str(row["segment_id"]),
            "phq8": float(row["phq8"]),
        }


# =========================
# Model: same architecture as audio CV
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

        # Same exact structure and names as the trained model
        self.regressor = nn.Sequential(
            nn.Flatten(),       # regressor.0
            nn.Linear(128, 64), # regressor.1
            nn.ReLU(),          # regressor.2
            nn.Dropout(0.3),    # regressor.3
            nn.Linear(64, 1),   # regressor.4
        )

    def forward(self, x):
        x = self.features(x)
        x = self.regressor(x)
        return x.squeeze(1)

    def extract_embedding(self, x):
        x = self.features(x)

        # Manually pass through the first part of regressor:
        # Flatten -> Linear(128, 64) -> ReLU
        x = self.regressor[0](x)  # Flatten
        x = self.regressor[1](x)  # Linear(128, 64)
        x = self.regressor[2](x)  # ReLU

        return x  # [batch, 64]

# =========================
# Embedding extraction
# =========================

@torch.no_grad()
def extract_segment_embeddings(model, loader):
    model.eval()
    rows = []

    for batch in loader:
        x = batch["x"].to(DEVICE)

        embeddings = model.extract_embedding(x).detach().cpu().numpy()

        pids = batch["participant_id"]
        seg_ids = batch["segment_id"]
        phq8_values = batch["phq8"]

        for pid, seg_id, phq8, emb in zip(pids, seg_ids, phq8_values, embeddings):
            row = {
                "participant_id": str(pid),
                "segment_id": str(seg_id),
                "phq8": float(phq8),
            }

            for i, value in enumerate(emb):
                row[f"audio_emb_{i}"] = float(value)

            rows.append(row)

    return pd.DataFrame(rows)


def aggregate_to_participant_level(segment_emb_df: pd.DataFrame, fold: int):
    emb_cols = [c for c in segment_emb_df.columns if c.startswith("audio_emb_")]

    participant_df = (
        segment_emb_df
        .groupby("participant_id", as_index=False)
        .agg(
            phq8=("phq8", "first"),
            n_segments=("segment_id", "count"),
            **{col: (col, "mean") for col in emb_cols}
        )
    )

    participant_df["fold"] = fold

    cols = ["participant_id", "fold", "phq8", "n_segments"] + emb_cols
    participant_df = participant_df[cols]

    return participant_df


def extract_fold_embeddings(audio_df: pd.DataFrame, folds_df: pd.DataFrame, fold: int):
    print("\n" + "=" * 60)
    print(f"Extracting audio embeddings for fold {fold}")
    print("=" * 60)

    val_participants = set(
        folds_df.loc[folds_df["fold"] == fold, "participant_id"].astype(str)
    )

    val_df = audio_df[
        audio_df["participant_id"].astype(str).isin(val_participants)
    ].copy()

    val_df = val_df.dropna(subset=["phq8"]).copy()

    print(f"Validation segments: {len(val_df)}")
    print(f"Validation participants: {val_df['participant_id'].nunique()}")

    model_path = AUDIO_MODEL_ROOT / f"fold_{fold}" / "best_model.pt"

    if not model_path.exists():
        raise FileNotFoundError(f"Could not find model checkpoint: {model_path}")

    model = SpeechCNNRegressor().to(DEVICE)
    model.load_state_dict(
        torch.load(model_path, map_location=DEVICE, weights_only=True)
    )
    model.eval()

    val_ds = MelSegmentDataset(val_df)
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    segment_emb_df = extract_segment_embeddings(model, val_loader)
    participant_emb_df = aggregate_to_participant_level(segment_emb_df, fold=fold)

    fold_dir = OUT_DIR / "audio_embeddings_by_fold" / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    segment_path = fold_dir / "audio_segment_embeddings.csv"
    participant_path = fold_dir / "audio_participant_embeddings.csv"

    segment_emb_df.to_csv(segment_path, index=False)
    participant_emb_df.to_csv(participant_path, index=False)

    print(f"[OK] Wrote segment embeddings: {segment_path}")
    print(f"[OK] Wrote participant embeddings: {participant_path}")

    return participant_emb_df


# =========================
# Main
# =========================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"RUN_NAME: {RUN_NAME}")
    print(f"Using device: {DEVICE}")
    print(f"AUDIO_INDEX_PATH: {AUDIO_INDEX_PATH}")
    print(f"FOLDS_PATH: {FOLDS_PATH}")
    print(f"AUDIO_MODEL_ROOT: {AUDIO_MODEL_ROOT}")
    print(f"OUT_PATH: {OUT_PATH}")

    audio_df = pd.read_csv(AUDIO_INDEX_PATH, dtype={"participant_id": str})
    folds_df = pd.read_csv(FOLDS_PATH, dtype={"participant_id": str})

    fold_participants = set(folds_df["participant_id"].astype(str))

    audio_df = audio_df[
        audio_df["participant_id"].astype(str).isin(fold_participants)
    ].copy()

    audio_df = audio_df.dropna(subset=["phq8"]).copy()

    print("\n=== Loaded data ===")
    print(f"Audio segments: {len(audio_df)}")
    print(f"Audio participants: {audio_df['participant_id'].nunique()}")
    print(f"Fold participants: {folds_df['participant_id'].nunique()}")

    all_participant_embeddings = []

    for fold in range(N_SPLITS):
        fold_emb_df = extract_fold_embeddings(
            audio_df=audio_df,
            folds_df=folds_df,
            fold=fold,
        )
        all_participant_embeddings.append(fold_emb_df)

    audio_oof_emb_df = pd.concat(all_participant_embeddings, ignore_index=True)

    audio_oof_emb_df = audio_oof_emb_df.sort_values(
        ["fold", "participant_id"]
    ).reset_index(drop=True)

    audio_oof_emb_df.to_csv(OUT_PATH, index=False)

    summary = {
        "run_name": RUN_NAME,
        "n_participants": int(audio_oof_emb_df["participant_id"].nunique()),
        "n_rows": int(len(audio_oof_emb_df)),
        "embedding_dim": len([c for c in audio_oof_emb_df.columns if c.startswith("audio_emb_")]),
        "output_path": str(OUT_PATH),
    }

    with open(OUT_DIR / "audio_oof_embeddings_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("=== AUDIO OOF EMBEDDINGS SUMMARY ===")
    print("=" * 60)
    print(f"Participants: {summary['n_participants']}")
    print(f"Rows: {summary['n_rows']}")
    print(f"Embedding dim: {summary['embedding_dim']}")
    print(f"[OK] Wrote audio OOF embeddings: {OUT_PATH}")


if __name__ == "__main__":
    main()