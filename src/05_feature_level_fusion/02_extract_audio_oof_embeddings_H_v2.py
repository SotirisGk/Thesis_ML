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

RUN_NAME = "audio_oof_embeddings_enhanced_cnn_H_repeat2"

AUDIO_INDEX_PATH = Path("data/processed/mel_segments_index.csv")
FOLDS_PATH = Path("data/processed/fusion_folds.csv")

# Χρησιμοποιούμε τα 5-fold checkpoints του Audio H repeat2
AUDIO_MODEL_ROOT = Path("models/audio_5fold_cv_enhanced_cnn_H_repeat2")

# Νέος φάκελος, ώστε να μη γράψουμε πάνω στα παλιά feature fusion αρχεία
OUT_DIR = Path("models/feature_fusion_v2_audio_H_repeat2")
OUT_PATH = OUT_DIR / "audio_oof_embeddings_v2.csv"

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
            nn.Flatten(),        # regressor.0
            nn.Linear(128, 64),  # regressor.1
            nn.ReLU(),           # regressor.2
            nn.Dropout(0.3),     # regressor.3
            nn.Linear(64, 1),    # regressor.4
        )

    def forward(self, x):
        x = self.features(x)
        x = self.regressor(x)
        return x.squeeze(1)

    def extract_embedding(self, x):
        """
        Εξάγει το 64-dimensional embedding πριν από το τελικό regression layer.
        """
        x = self.features(x)
        x = self.regressor[0](x)  # Flatten
        x = self.regressor[1](x)  # Linear(128, 64)
        x = self.regressor[2](x)  # ReLU
        return x  # [batch, 64]


# =========================
# Utilities
# =========================

def load_model_state(model: nn.Module, path: Path):
    """
    Compatible loading for different PyTorch versions.
    """
    try:
        state_dict = torch.load(path, map_location=DEVICE, weights_only=True)
    except TypeError:
        state_dict = torch.load(path, map_location=DEVICE)

    model.load_state_dict(state_dict)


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

        if not np.all(np.isfinite(embeddings)):
            raise ValueError("Model produced NaN or infinite embeddings.")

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
    """
    Για κάθε συμμετέχοντα υπολογίζουμε mean και std των segment-level embeddings.
    Το output είναι συμβατό με το feature_fusion_v2 script, δηλαδή στήλες:
    audio_emb_mean_0 ... audio_emb_mean_63
    audio_emb_std_0 ... audio_emb_std_63
    """
    emb_cols = [c for c in segment_emb_df.columns if c.startswith("audio_emb_")]

    grouped = segment_emb_df.groupby("participant_id", as_index=False)

    base_df = grouped.agg(
        phq8=("phq8", "first"),
        n_segments=("segment_id", "count"),
    )

    mean_df = grouped[emb_cols].mean()
    std_df = grouped[emb_cols].std()

    # Αν κάποιος συμμετέχων έχει μόνο ένα segment, το std βγαίνει NaN.
    # Το αντικαθιστούμε με 0.
    std_df = std_df.fillna(0.0)

    mean_df = mean_df.rename(
        columns={col: col.replace("audio_emb_", "audio_emb_mean_") for col in emb_cols}
    )

    std_df = std_df.rename(
        columns={col: col.replace("audio_emb_", "audio_emb_std_") for col in emb_cols}
    )

    participant_df = base_df.merge(mean_df, on="participant_id", how="inner")
    participant_df = participant_df.merge(std_df, on="participant_id", how="inner")

    participant_df["fold"] = int(fold)

    mean_cols = [c for c in participant_df.columns if c.startswith("audio_emb_mean_")]
    std_cols = [c for c in participant_df.columns if c.startswith("audio_emb_std_")]

    cols = ["participant_id", "fold", "phq8", "n_segments"] + mean_cols + std_cols
    participant_df = participant_df[cols]

    return participant_df


def extract_fold_embeddings(audio_df: pd.DataFrame, folds_df: pd.DataFrame, fold: int):
    print("\n" + "=" * 60)
    print(f"Extracting Audio H embeddings for fold {fold}")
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
    load_model_state(model, model_path)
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
    participant_emb_df = aggregate_to_participant_level(
        segment_emb_df,
        fold=fold,
    )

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

    mean_cols = [c for c in audio_oof_emb_df.columns if c.startswith("audio_emb_mean_")]
    std_cols = [c for c in audio_oof_emb_df.columns if c.startswith("audio_emb_std_")]

    summary = {
        "run_name": RUN_NAME,
        "audio_model_root": str(AUDIO_MODEL_ROOT),
        "n_participants": int(audio_oof_emb_df["participant_id"].nunique()),
        "n_rows": int(len(audio_oof_emb_df)),
        "embedding_mean_dim": int(len(mean_cols)),
        "embedding_std_dim": int(len(std_cols)),
        "total_embedding_dim": int(len(mean_cols) + len(std_cols)),
        "output_path": str(OUT_PATH),
    }

    with open(OUT_DIR / "audio_oof_embeddings_v2_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("=== AUDIO H OOF EMBEDDINGS V2 SUMMARY ===")
    print("=" * 60)
    print(f"Participants: {summary['n_participants']}")
    print(f"Rows: {summary['n_rows']}")
    print(f"Embedding mean dim: {summary['embedding_mean_dim']}")
    print(f"Embedding std dim: {summary['embedding_std_dim']}")
    print(f"Total embedding dim: {summary['total_embedding_dim']}")
    print(f"[OK] Wrote audio OOF embeddings V2: {OUT_PATH}")


if __name__ == "__main__":
    main()