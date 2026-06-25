from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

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
RUN_NAME = "text_run_longformer_F"

LEARNING_RATE = 2e-5
EPOCHS = 7
MAX_LENGTH = 1024
BATCH_SIZE = 1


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


def main():
    data_path = Path("data/processed/dataset_text_labeled.csv")
    df = pd.read_csv(data_path, dtype={"participant_id": str})

    train_df = df[df["split"] == "train"].copy()
    dev_df = df[df["split"] == "dev"].copy()

    print("Run name:", RUN_NAME)
    print("Model:", MODEL_NAME)
    print("Train samples:", len(train_df))
    print("Dev samples:", len(dev_df))
    print("learning_rate:", LEARNING_RATE)
    print("epochs:", EPOCHS)
    print("max_length:", MAX_LENGTH)
    print("batch_size:", BATCH_SIZE)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = TextDataset(
        train_df["text"].tolist(),
        train_df["phq8"].tolist(),
        tokenizer,
        max_length=MAX_LENGTH,
    )

    dev_dataset = TextDataset(
        dev_df["text"].tolist(),
        dev_df["phq8"].tolist(),
        tokenizer,
        max_length=MAX_LENGTH,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=1,
        problem_type="regression",
    )

    output_dir = f"models/text_model/{RUN_NAME}"

    training_args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_dir="logs",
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
        eval_dataset=dev_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    results = trainer.evaluate()

    print("\n=== FINAL RESULTS ===")
    for k, v in results.items():
        print(f"{k}: {v}")

    pred_output = trainer.predict(dev_dataset)
    preds = pred_output.predictions.squeeze()

    dev_pred_df = pd.DataFrame({
        "participant_id": dev_df["participant_id"].values,
        "split": dev_df["split"].values,
        "phq8_true": dev_df["phq8"].values,
        "phq8_pred_text": preds,
    })

    pred_path = Path(output_dir) / "dev_predictions_participant.csv"
    dev_pred_df.to_csv(pred_path, index=False)

    save_dir = Path(output_dir) / "best_model"
    trainer.save_model(str(save_dir))

    results_path = Path(output_dir) / "final_results.txt"
    with open(results_path, "w", encoding="utf-8") as f:
        for k, v in results.items():
            f.write(f"{k}: {v}\n")

    print(f"[OK] Saved predictions to {pred_path}")
    print(f"[OK] Saved model to {save_dir}")
    print(f"[OK] Saved results to {results_path}")


if __name__ == "__main__":
    main()