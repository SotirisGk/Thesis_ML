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

RUN_NAME = "text_oof_embeddings_v2_longformer_F_mean_pooling"

MODEL_NAME = "allenai/longformer-base-4096"

DATA_PATH = Path("data/processed/dataset_text.csv")
FOLDS_PATH = Path("data/processed/fusion_folds.csv")

TEXT_MODEL_ROOT = Path("models/text_model/text_5fold_cv_longformer_F")

OUT_DIR = Path("models/feature_fusion_v2")
OUT_PATH = OUT_DIR / "text_oof_embeddings_v2.csv"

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
# Pooling
# ======================

def mean_pool_last_hidden_state(last_hidden_state, attention_mask):
    """
    Mean pooling over non-padding tokens.

    last_hidden_state: [batch, seq_len, hidden_size]
    attention_mask:    [batch, seq_len]
    """

    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)  # [B, L, 1]

    masked_hidden = last_hidden_state * mask
    summed = masked_hidden.sum(dim=1)  # [B, H]

    counts = mask.sum(dim=1).clamp(min=1e-6)  # [B, 1]

    mean_pooled = summed / counts

    return mean_pooled  # [B, H]


# ======================
# Embedding extraction
# ======================

@torch.no_grad()
def extract_text_embeddings_v2(model, loader):
    model.eval()
    rows = []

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

        # V2: mean pooling over valid tokens instead of CLS token
        embeddings = mean_pool_last_hidden_state(
            last_hidden_state=outputs.last_hidden_state,
            attention_mask=attention_mask,
        ).detach().cpu().numpy()

        pids = batch["participant_id"]
        phq8_values = batch["phq8"]

        for pid, phq8, emb in zip(pids, phq8_values, embeddings):
            row = {
                "participant_id": str(pid),
                "phq8": float(phq8),
            }

            for i, value in enumerate(emb):
                row[f"text_emb_mean_{i}"] = float(value)

            rows.append(row)

    return pd.DataFrame(rows)


def extract_fold_embeddings(
    df: pd.DataFrame,
    folds_df: pd.DataFrame,
    tokenizer,
    fold: int,
):
    print("\n" + "=" * 70)
    print(f"Extracting TEXT V2 embeddings for fold {fold}")
    print("=" * 70)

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

    fold_emb_df = extract_text_embeddings_v2(model, val_loader)
    fold_emb_df["fold"] = fold

    emb_cols = [c for c in fold_emb_df.columns if c.startswith("text_emb_mean_")]
    fold_emb_df = fold_emb_df[["participant_id", "fold", "phq8"] + emb_cols]

    fold_dir = OUT_DIR / "text_v2_embeddings_by_fold" / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    fold_path = fold_dir / "text_participant_embeddings_v2.csv"
    fold_emb_df.to_csv(fold_path, index=False)

    print(f"[OK] Wrote fold text embeddings V2: {fold_path}")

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

    emb_cols = [c for c in text_oof_emb_df.columns if c.startswith("text_emb_mean_")]

    summary = {
        "run_name": RUN_NAME,
        "n_participants": int(text_oof_emb_df["participant_id"].nunique()),
        "n_rows": int(len(text_oof_emb_df)),
        "text_embedding_dim": int(len(emb_cols)),
        "pooling": "mean_pooling_over_non_padding_tokens",
        "output_path": str(OUT_PATH),
    }

    with open(OUT_DIR / "text_oof_embeddings_v2_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("=== TEXT OOF EMBEDDINGS V2 SUMMARY ===")
    print("=" * 70)
    print(f"Participants: {summary['n_participants']}")
    print(f"Rows: {summary['n_rows']}")
    print(f"Text embedding dim: {summary['text_embedding_dim']}")
    print(f"Pooling: {summary['pooling']}")
    print(f"[OK] Wrote text OOF embeddings V2: {OUT_PATH}")


if __name__ == "__main__":
    main()