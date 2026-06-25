from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset, DataLoader

from transformers import AutoTokenizer, AutoModelForSequenceClassification


# ======================
# Config
# ======================

RUN_NAME = "text_oof_embeddings_longformer_F"

MODEL_NAME = "allenai/longformer-base-4096"

DATA_PATH = Path("data/processed/dataset_text.csv")
FOLDS_PATH = Path("data/processed/fusion_folds.csv")

TEXT_MODEL_ROOT = Path("models/text_model/text_5fold_cv_longformer_F")
OUT_DIR = Path("models/feature_fusion")
OUT_PATH = OUT_DIR / "text_oof_embeddings.csv"

MAX_LENGTH = 1024
BATCH_SIZE = 1
N_SPLITS = 5

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ======================
# Dataset
# ======================

class TextEmbeddingDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        max_length: int,
    ):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

        self.encodings = tokenizer(
            self.df["text"].tolist(),
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors=None,
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        item = {
            key: torch.tensor(values[idx], dtype=torch.long)
            for key, values in self.encodings.items()
        }

        item["participant_id"] = str(row["participant_id"])
        item["phq8"] = float(row["phq8"])

        return item


# ======================
# Embedding extraction
# ======================

@torch.no_grad()
def extract_text_embeddings(model, loader):
    model.eval()
    rows = []

    # We need the base Longformer encoder inside the sequence classification model.
    # For LongformerForSequenceClassification, this is model.longformer.
    if not hasattr(model, "longformer"):
        raise AttributeError(
            "The loaded model does not expose `model.longformer`. "
            "Check the model class."
        )

    encoder = model.longformer

    for batch in loader:
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)

        outputs = encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )

        # CLS token representation from last hidden state
        # Shape: [batch, hidden_size]
        cls_embeddings = outputs.last_hidden_state[:, 0, :].detach().cpu().numpy()

        pids = batch["participant_id"]
        phq8_values = batch["phq8"]

        for pid, phq8, emb in zip(pids, phq8_values, cls_embeddings):
            row = {
                "participant_id": str(pid),
                "phq8": float(phq8),
            }

            for i, value in enumerate(emb):
                row[f"text_emb_{i}"] = float(value)

            rows.append(row)

    return pd.DataFrame(rows)


def extract_fold_embeddings(
    df: pd.DataFrame,
    folds_df: pd.DataFrame,
    tokenizer,
    fold: int,
):
    print("\n" + "=" * 60)
    print(f"Extracting text embeddings for fold {fold}")
    print("=" * 60)

    val_participants = set(
        folds_df.loc[folds_df["fold"] == fold, "participant_id"].astype(str)
    )

    val_df = df[
        df["participant_id"].astype(str).isin(val_participants)
    ].copy()

    val_df = val_df.dropna(subset=["phq8", "text"]).copy()

    print(f"Validation text rows/participants: {len(val_df)}")
    print(f"Validation unique participants: {val_df['participant_id'].nunique()}")

    model_path = TEXT_MODEL_ROOT / f"fold_{fold}" / "best_model"

    if not model_path.exists():
        raise FileNotFoundError(f"Could not find text model directory: {model_path}")

    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path),
        num_labels=1,
        problem_type="regression",
    ).to(DEVICE)

    model.eval()

    val_ds = TextEmbeddingDataset(
        df=val_df,
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    fold_emb_df = extract_text_embeddings(model, val_loader)
    fold_emb_df["fold"] = fold

    # Keep clean column order
    emb_cols = [c for c in fold_emb_df.columns if c.startswith("text_emb_")]
    fold_emb_df = fold_emb_df[["participant_id", "fold", "phq8"] + emb_cols]

    fold_dir = OUT_DIR / "text_embeddings_by_fold" / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    fold_path = fold_dir / "text_participant_embeddings.csv"
    fold_emb_df.to_csv(fold_path, index=False)

    print(f"[OK] Wrote fold text embeddings: {fold_path}")

    return fold_emb_df


# ======================
# Main
# ======================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"RUN_NAME: {RUN_NAME}")
    print(f"Using device: {DEVICE}")
    print(f"MODEL_NAME: {MODEL_NAME}")
    print(f"DATA_PATH: {DATA_PATH}")
    print(f"FOLDS_PATH: {FOLDS_PATH}")
    print(f"TEXT_MODEL_ROOT: {TEXT_MODEL_ROOT}")
    print(f"OUT_PATH: {OUT_PATH}")
    print(f"MAX_LENGTH: {MAX_LENGTH}")
    print(f"BATCH_SIZE: {BATCH_SIZE}")

    df = pd.read_csv(DATA_PATH, dtype={"participant_id": str})
    folds_df = pd.read_csv(FOLDS_PATH, dtype={"participant_id": str})

    fold_participants = set(folds_df["participant_id"].astype(str))

    df = df[
        df["participant_id"].astype(str).isin(fold_participants)
    ].copy()

    df = df.dropna(subset=["phq8", "text"]).copy()

    print("\n=== Loaded text data ===")
    print(f"Text rows/participants: {len(df)}")
    print(f"Unique participants: {df['participant_id'].nunique()}")
    print(f"Fold participants: {folds_df['participant_id'].nunique()}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    all_fold_embeddings = []

    for fold in range(N_SPLITS):
        fold_emb_df = extract_fold_embeddings(
            df=df,
            folds_df=folds_df,
            tokenizer=tokenizer,
            fold=fold,
        )
        all_fold_embeddings.append(fold_emb_df)

    text_oof_emb_df = pd.concat(all_fold_embeddings, ignore_index=True)

    text_oof_emb_df = text_oof_emb_df.sort_values(
        ["fold", "participant_id"]
    ).reset_index(drop=True)

    text_oof_emb_df.to_csv(OUT_PATH, index=False)

    emb_cols = [c for c in text_oof_emb_df.columns if c.startswith("text_emb_")]

    summary = {
        "run_name": RUN_NAME,
        "n_participants": int(text_oof_emb_df["participant_id"].nunique()),
        "n_rows": int(len(text_oof_emb_df)),
        "embedding_dim": int(len(emb_cols)),
        "output_path": str(OUT_PATH),
    }

    with open(OUT_DIR / "text_oof_embeddings_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("=== TEXT OOF EMBEDDINGS SUMMARY ===")
    print("=" * 60)
    print(f"Participants: {summary['n_participants']}")
    print(f"Rows: {summary['n_rows']}")
    print(f"Embedding dim: {summary['embedding_dim']}")
    print(f"[OK] Wrote text OOF embeddings: {OUT_PATH}")


if __name__ == "__main__":
    main()