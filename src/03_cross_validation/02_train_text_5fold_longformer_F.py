from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ======================
# TRAINING CONFIG
# ======================

MODEL_NAME = "allenai/longformer-base-4096"
RUN_NAME = "text_5fold_cv_longformer_F"

DATA_PATH = Path("data/processed/dataset_text.csv")
FOLDS_PATH = Path("data/processed/fusion_folds.csv")

OUTPUT_ROOT = Path("models/text_model") / RUN_NAME

LEARNING_RATE = 2e-5
EPOCHS = 7
MAX_LENGTH = 1024
BATCH_SIZE = 1
N_SPLITS = 5


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length: int):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float)
        return item


def compute_metrics(eval_pred):
    preds, labels = eval_pred
    preds = preds.squeeze()

    mae = mean_absolute_error(labels, preds)
    rmse = np.sqrt(mean_squared_error(labels, preds))
    r2 = r2_score(labels, preds)

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
    }


def regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2


def train_one_fold(
    df: pd.DataFrame,
    folds_df: pd.DataFrame,
    tokenizer,
    fold: int,
):
    fold_dir = OUTPUT_ROOT / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print(f"TEXT FOLD {fold}")
    print("=" * 60)

    val_participants = set(
        folds_df.loc[folds_df["fold"] == fold, "participant_id"].astype(str)
    )

    train_participants = set(
        folds_df.loc[folds_df["fold"] != fold, "participant_id"].astype(str)
    )

    train_df = df[df["participant_id"].astype(str).isin(train_participants)].copy()
    val_df = df[df["participant_id"].astype(str).isin(val_participants)].copy()

    train_df = train_df.dropna(subset=["phq8", "text"]).copy()
    val_df = val_df.dropna(subset=["phq8", "text"]).copy()

    print(f"Train samples/participants: {len(train_df)}")
    print(f"Val samples/participants: {len(val_df)}")

    train_dataset = TextDataset(
        train_df["text"].tolist(),
        train_df["phq8"].tolist(),
        tokenizer,
        max_length=MAX_LENGTH,
    )

    val_dataset = TextDataset(
        val_df["text"].tolist(),
        val_df["phq8"].tolist(),
        tokenizer,
        max_length=MAX_LENGTH,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=1,
        problem_type="regression",
    )

    training_args = TrainingArguments(
        output_dir=str(fold_dir),
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_dir=str(fold_dir / "logs"),
        load_best_model_at_end=True,
        metric_for_best_model="mae",
        greater_is_better=False,
        report_to=[],
        save_total_limit=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    results = trainer.evaluate()

    print("\n=== FINAL FOLD RESULTS ===")
    print(f"fold: {fold}")
    for k, v in results.items():
        print(f"{k}: {v}")

    pred_output = trainer.predict(val_dataset)
    preds = pred_output.predictions.squeeze()

    val_pred_df = pd.DataFrame(
        {
            "participant_id": val_df["participant_id"].values,
            "fold": fold,
            "phq8_true": val_df["phq8"].values,
            "phq8_pred_text": preds,
        }
    )

    # Explicit metric calculation from saved predictions
    mae, rmse, r2 = regression_metrics(
        val_pred_df["phq8_true"],
        val_pred_df["phq8_pred_text"],
    )

    fold_metrics = {
        "fold": fold,
        "val_mae": mae,
        "val_rmse": rmse,
        "val_r2": r2,
        "train_participants": len(train_df),
        "val_participants": len(val_df),
    }

    val_pred_df.to_csv(fold_dir / "val_predictions_participant.csv", index=False)

    with open(fold_dir / "fold_metrics.json", "w", encoding="utf-8") as f:
        json.dump(fold_metrics, f, indent=2)

    with open(fold_dir / "final_results.txt", "w", encoding="utf-8") as f:
        for k, v in results.items():
            f.write(f"{k}: {v}\n")
        f.write("\nExplicit prediction metrics:\n")
        f.write(f"val_mae: {mae}\n")
        f.write(f"val_rmse: {rmse}\n")
        f.write(f"val_r2: {r2}\n")

    save_dir = fold_dir / "best_model"
    trainer.save_model(str(save_dir))

    print(f"[OK] Saved fold predictions to {fold_dir / 'val_predictions_participant.csv'}")
    print(f"[OK] Saved fold model to {save_dir}")

    return fold_metrics, val_pred_df


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    print(f"RUN_NAME: {RUN_NAME}")
    print(f"MODEL_NAME: {MODEL_NAME}")
    print(f"DATA_PATH: {DATA_PATH}")
    print(f"FOLDS_PATH: {FOLDS_PATH}")
    print(f"LEARNING_RATE: {LEARNING_RATE}")
    print(f"EPOCHS: {EPOCHS}")
    print(f"MAX_LENGTH: {MAX_LENGTH}")
    print(f"BATCH_SIZE: {BATCH_SIZE}")
    print(f"N_SPLITS: {N_SPLITS}")

    df = pd.read_csv(DATA_PATH, dtype={"participant_id": str})
    folds_df = pd.read_csv(FOLDS_PATH, dtype={"participant_id": str})

    # Keep only participants used in fusion folds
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

    all_fold_metrics = []
    all_val_predictions = []

    for fold in range(N_SPLITS):
        fold_metrics, val_pred_df = train_one_fold(
            df=df,
            folds_df=folds_df,
            tokenizer=tokenizer,
            fold=fold,
        )

        all_fold_metrics.append(fold_metrics)
        all_val_predictions.append(val_pred_df)

    metrics_df = pd.DataFrame(all_fold_metrics)
    predictions_df = pd.concat(all_val_predictions, ignore_index=True)

    metrics_out = OUTPUT_ROOT / "cv_metrics_by_fold.csv"
    predictions_out = OUTPUT_ROOT / "cv_val_predictions_text.csv"

    metrics_df.to_csv(metrics_out, index=False)
    predictions_df.to_csv(predictions_out, index=False)

    print("\n" + "=" * 60)
    print("=== TEXT CV SUMMARY ===")
    print("=" * 60)

    print("\nMetrics by fold:")
    print(metrics_df[["fold", "val_mae", "val_rmse", "val_r2"]])

    summary = {
        "mae_mean": metrics_df["val_mae"].mean(),
        "mae_std": metrics_df["val_mae"].std(),
        "rmse_mean": metrics_df["val_rmse"].mean(),
        "rmse_std": metrics_df["val_rmse"].std(),
        "r2_mean": metrics_df["val_r2"].mean(),
        "r2_std": metrics_df["val_r2"].std(),
    }

    print("\nMean ± std:")
    print(f"MAE:  {summary['mae_mean']:.4f} ± {summary['mae_std']:.4f}")
    print(f"RMSE: {summary['rmse_mean']:.4f} ± {summary['rmse_std']:.4f}")
    print(f"R²:   {summary['r2_mean']:.4f} ± {summary['r2_std']:.4f}")

    with open(OUTPUT_ROOT / "cv_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[OK] Wrote fold metrics: {metrics_out}")
    print(f"[OK] Wrote OOF text predictions: {predictions_out}")


if __name__ == "__main__":
    main()