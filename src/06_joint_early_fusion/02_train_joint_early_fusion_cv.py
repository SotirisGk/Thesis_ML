from __future__ import annotations

from pathlib import Path
import json
import math
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from transformers import AutoTokenizer, AutoModelForSequenceClassification

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =========================
# Config
# =========================

RUN_NAME = "joint_early_fusion_full_ft_cv_audio_H_repeat2"

PARTICIPANT_INDEX_PATH = Path("data/processed/early_fusion_participant_index.csv")

TEXT_MODEL_ROOT = Path("models/text_model/text_5fold_cv_longformer_F")
AUDIO_MODEL_ROOT = Path("models/audio_5fold_cv_enhanced_cnn_H_repeat2")

MODEL_NAME = "allenai/longformer-base-4096"

OUT_DIR = Path("models/early_fusion_joint") / RUN_NAME

N_SPLITS = 5

MAX_LENGTH = 1024

# Keep this conservative because each participant loads K spectrogram segments.
# If CUDA OOM happens, reduce to 4.
K_AUDIO_SEGMENTS = 8

BATCH_SIZE = 1
EPOCHS = 5

TEXT_LR = 1e-5
AUDIO_LR = 5e-4
FUSION_LR = 1e-4
WEIGHT_DECAY = 0.01

DROPOUT = 0.3
GRAD_CLIP_NORM = 1.0

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

USE_AMP = torch.cuda.is_available()


# =========================
# Reproducibility
# =========================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================
# Metrics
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


# =========================
# Dataset
# =========================

class JointFusionParticipantDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        max_length: int,
        k_audio_segments: int,
        mode: str,
    ):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.k_audio_segments = k_audio_segments
        self.mode = mode

        assert self.mode in {"train", "val"}

        self.encodings = tokenizer(
            self.df["text"].tolist(),
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors=None,
        )

    def __len__(self):
        return len(self.df)

    def _select_audio_paths(self, paths: list[str], idx: int):
        """
        Training:
            random sample K segments each time.
        Validation:
            deterministic evenly-spaced K segments.
        """

        n = len(paths)

        if n == 0:
            raise ValueError("Participant has zero audio segments.")

        if self.mode == "train":
            if n >= self.k_audio_segments:
                selected = random.sample(paths, self.k_audio_segments)
            else:
                selected = paths.copy()
                while len(selected) < self.k_audio_segments:
                    selected.append(random.choice(paths))
            return selected

        # Validation: deterministic selection
        if n >= self.k_audio_segments:
            indices = np.linspace(0, n - 1, self.k_audio_segments).round().astype(int)
            return [paths[i] for i in indices]

        selected = paths.copy()
        while len(selected) < self.k_audio_segments:
            selected.append(paths[-1])
        return selected

    def _load_audio_tensor(self, selected_paths: list[str]):
        segments = []

        for p in selected_paths:
            x = np.load(p).astype(np.float32)  # [64, 256]

            # Per-segment normalization
            x_mean = x.mean()
            x_std = x.std()
            if x_std < 1e-6:
                x_std = 1e-6
            x = (x - x_mean) / x_std

            x = np.expand_dims(x, axis=0)  # [1, 64, 256]
            segments.append(x)

        audio = np.stack(segments, axis=0)  # [K, 1, 64, 256]
        return torch.tensor(audio, dtype=torch.float32)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        item = {
            key: torch.tensor(values[idx], dtype=torch.long)
            for key, values in self.encodings.items()
        }

        paths = json.loads(row["audio_segment_paths_json"])
        selected_paths = self._select_audio_paths(paths, idx)

        item["audio"] = self._load_audio_tensor(selected_paths)
        item["labels"] = torch.tensor(float(row["phq8"]), dtype=torch.float32)

        item["participant_id"] = str(row["participant_id"])

        return item


# =========================
# Audio model: Audio H enhanced CNN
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
        Extract the 64-dimensional audio representation before the final
        regression layer.
        """
        x = self.features(x)
        x = self.regressor[0](x)  # Flatten
        x = self.regressor[1](x)  # Linear(128, 64)
        x = self.regressor[2](x)  # ReLU
        return x  # [batch, 64]


# =========================
# Joint multimodal model
# =========================

class JointEarlyFusionRegressor(nn.Module):
    def __init__(
        self,
        text_model,
        audio_model: SpeechCNNRegressor,
        hidden_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.text_model = text_model
        self.audio_model = audio_model

        # Longformer hidden size is usually 768.
        text_hidden_size = self.text_model.config.hidden_size
        audio_hidden_size = 64

        fusion_input_dim = text_hidden_size + audio_hidden_size

        self.fusion_head = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def mean_pool_text(self, last_hidden_state, attention_mask):
        mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
        masked_hidden = last_hidden_state * mask
        summed = masked_hidden.sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-6)
        return summed / counts

    def forward(self, input_ids, attention_mask, audio):
        """
        input_ids:      [B, L]
        attention_mask: [B, L]
        audio:          [B, K, 1, 64, 256]
        """

        # Text branch
        text_outputs = self.text_model.longformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )

        text_repr = self.mean_pool_text(
            text_outputs.last_hidden_state,
            attention_mask,
        )  # [B, 768]

        # Audio branch
        bsz, k, c, h, w = audio.shape
        audio_flat = audio.view(bsz * k, c, h, w)  # [B*K, 1, 64, 256]

        seg_emb = self.audio_model.extract_embedding(audio_flat)  # [B*K, 64]
        seg_emb = seg_emb.view(bsz, k, -1)  # [B, K, 64]

        audio_repr = seg_emb.mean(dim=1)  # [B, 64]

        # Fusion
        fused = torch.cat([text_repr, audio_repr], dim=1)

        out = self.fusion_head(fused).squeeze(1)

        return out


# =========================
# Loading utilities
# =========================

def load_torch_state(path: Path, map_location):
    """
    Compatible checkpoint loading for different PyTorch versions.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


# =========================
# Load fold-specific initialized model
# =========================

def load_joint_model_for_fold(fold: int):
    print(f"\nLoading fold-specific unimodal initializations for fold {fold}")

    text_model_path = TEXT_MODEL_ROOT / f"fold_{fold}" / "best_model"
    audio_model_path = AUDIO_MODEL_ROOT / f"fold_{fold}" / "best_model.pt"

    if not text_model_path.exists():
        raise FileNotFoundError(f"Missing text model: {text_model_path}")

    if not audio_model_path.exists():
        raise FileNotFoundError(f"Missing audio model: {audio_model_path}")

    text_model = AutoModelForSequenceClassification.from_pretrained(
        str(text_model_path),
        num_labels=1,
        problem_type="regression",
    )

    # Save memory via gradient checkpointing if supported.
    try:
        text_model.gradient_checkpointing_enable()
        print("[OK] Enabled Longformer gradient checkpointing")
    except Exception:
        print("[WARN] Could not enable gradient checkpointing")

    audio_model = SpeechCNNRegressor()
    audio_model.load_state_dict(
        load_torch_state(audio_model_path, map_location="cpu")
    )

    model = JointEarlyFusionRegressor(
        text_model=text_model,
        audio_model=audio_model,
        hidden_dim=256,
        dropout=DROPOUT,
    )

    return model


# =========================
# Train / Eval
# =========================

def create_optimizer(model: JointEarlyFusionRegressor):
    text_params = list(model.text_model.parameters())
    audio_params = list(model.audio_model.parameters())
    fusion_params = list(model.fusion_head.parameters())

    optimizer = torch.optim.AdamW(
        [
            {"params": text_params, "lr": TEXT_LR, "weight_decay": WEIGHT_DECAY},
            {"params": audio_params, "lr": AUDIO_LR, "weight_decay": WEIGHT_DECAY},
            {"params": fusion_params, "lr": FUSION_LR, "weight_decay": WEIGHT_DECAY},
        ]
    )

    return optimizer


def train_one_epoch(model, loader, optimizer, criterion, scaler):
    model.train()

    total_loss = 0.0
    total_count = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        audio = batch["audio"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        if USE_AMP:
            with torch.cuda.amp.autocast():
                preds = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    audio=audio,
                )
                loss = criterion(preds, labels)

            if not torch.isfinite(loss):
                raise ValueError("Training loss became NaN or infinite.")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()
        else:
            preds = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                audio=audio,
            )
            loss = criterion(preds, labels)

            if not torch.isfinite(loss):
                raise ValueError("Training loss became NaN or infinite.")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_count += bs

    return total_loss / max(total_count, 1)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()

    rows = []

    for batch in loader:
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        audio = batch["audio"].to(DEVICE)
        labels = batch["labels"].cpu().numpy()
        pids = batch["participant_id"]

        preds = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            audio=audio,
        ).detach().cpu().numpy()

        if not np.all(np.isfinite(preds)):
            raise ValueError("Model produced NaN or infinite predictions.")

        for pid, y_true, y_pred in zip(pids, labels, preds):
            rows.append(
                {
                    "participant_id": str(pid),
                    "phq8_true": float(y_true),
                    "phq8_pred_joint": float(y_pred),
                }
            )

    pred_df = pd.DataFrame(rows)

    mae, rmse, r2 = regression_metrics(
        pred_df["phq8_true"],
        pred_df["phq8_pred_joint"],
    )

    return pred_df, mae, rmse, r2


def train_fold(df: pd.DataFrame, tokenizer, fold: int):
    fold_dir = OUT_DIR / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(f"JOINT EARLY FUSION CV AUDIO H REPEAT2 | FOLD {fold}")
    print("=" * 80)

    train_df = df[df["fold"].astype(int) != fold].copy()
    val_df = df[df["fold"].astype(int) == fold].copy()

    print(f"Train participants: {len(train_df)}")
    print(f"Val participants: {len(val_df)}")

    train_ds = JointFusionParticipantDataset(
        df=train_df,
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
        k_audio_segments=K_AUDIO_SEGMENTS,
        mode="train",
    )

    val_ds = JointFusionParticipantDataset(
        df=val_df,
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
        k_audio_segments=K_AUDIO_SEGMENTS,
        mode="val",
    )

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

    model = load_joint_model_for_fold(fold).to(DEVICE)

    optimizer = create_optimizer(model)
    criterion = nn.MSELoss()
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

    best_val_mae = float("inf")
    best_path = fold_dir / "best_joint_model.pt"

    epoch_rows = []

    for epoch in range(1, EPOCHS + 1):
        try:
            train_loss = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                criterion=criterion,
                scaler=scaler,
            )

            val_pred_df, val_mae, val_rmse, val_r2 = evaluate(model, val_loader)

        except ValueError as e:
            print(f"[WARNING] Non-finite value detected at fold {fold}, epoch {epoch}.")
            print(f"[WARNING] {e}")
            print("[INFO] Stopping this fold and keeping the best checkpoint so far.")
            break

        print(
            f"Epoch {epoch}/{EPOCHS} | "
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
            }
        )

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(model.state_dict(), best_path)
            print(f"[OK] Saved best joint model: {best_path}")

    if not best_path.exists():
        raise RuntimeError(
            f"No valid checkpoint was saved for fold {fold}. "
            "Consider lowering learning rates or reducing K_AUDIO_SEGMENTS."
        )

    # Reload best model for final fold predictions
    model.load_state_dict(
        load_torch_state(best_path, map_location=DEVICE)
    )

    val_pred_df, val_mae, val_rmse, val_r2 = evaluate(model, val_loader)

    val_pred_df["fold"] = int(fold)
    val_pred_df.to_csv(fold_dir / "val_predictions_joint.csv", index=False)
    pd.DataFrame(epoch_rows).to_csv(fold_dir / "epoch_metrics.csv", index=False)

    fold_metrics = {
        "fold": int(fold),
        "val_mae": float(val_mae),
        "val_rmse": float(val_rmse),
        "val_r2": float(val_r2),
        "train_participants": int(len(train_df)),
        "val_participants": int(len(val_df)),
        "best_model_path": str(best_path),
    }

    with open(fold_dir / "fold_metrics.json", "w", encoding="utf-8") as f:
        json.dump(fold_metrics, f, indent=2)

    print("\n=== FINAL FOLD RESULTS ===")
    print(json.dumps(fold_metrics, indent=2))

    # Clear memory
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return fold_metrics, val_pred_df


# =========================
# Main
# =========================

def main():
    set_seed(SEED)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"RUN_NAME: {RUN_NAME}")
    print(f"DEVICE: {DEVICE}")
    print(f"USE_AMP: {USE_AMP}")
    print(f"MAX_LENGTH: {MAX_LENGTH}")
    print(f"K_AUDIO_SEGMENTS: {K_AUDIO_SEGMENTS}")
    print(f"BATCH_SIZE: {BATCH_SIZE}")
    print(f"EPOCHS: {EPOCHS}")
    print(f"TEXT_LR: {TEXT_LR}")
    print(f"AUDIO_LR: {AUDIO_LR}")
    print(f"FUSION_LR: {FUSION_LR}")
    print(f"TEXT_MODEL_ROOT: {TEXT_MODEL_ROOT}")
    print(f"AUDIO_MODEL_ROOT: {AUDIO_MODEL_ROOT}")
    print(f"PARTICIPANT_INDEX_PATH: {PARTICIPANT_INDEX_PATH}")
    print(f"OUT_DIR: {OUT_DIR}")

    df = pd.read_csv(PARTICIPANT_INDEX_PATH, dtype={"participant_id": str})

    # Keep only labeled participants with fold
    labeled_df = df[df["phq8"].notna()].copy()
    labeled_df = labeled_df[labeled_df["fold"].notna()].copy()

    labeled_df["fold"] = labeled_df["fold"].astype(int)

    print("\n=== Loaded participant index ===")
    print(f"Labeled participants: {len(labeled_df)}")
    print("Fold counts:")
    print(labeled_df["fold"].value_counts().sort_index())

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    all_metrics = []
    all_predictions = []

    for fold in range(N_SPLITS):
        fold_metrics, fold_pred_df = train_fold(
            df=labeled_df,
            tokenizer=tokenizer,
            fold=fold,
        )

        all_metrics.append(fold_metrics)
        all_predictions.append(fold_pred_df)

    metrics_df = pd.DataFrame(all_metrics)
    predictions_df = pd.concat(all_predictions, ignore_index=True)

    metrics_path = OUT_DIR / "joint_early_fusion_cv_metrics_by_fold.csv"
    predictions_path = OUT_DIR / "joint_early_fusion_oof_predictions.csv"

    metrics_df.to_csv(metrics_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)

    summary = {
        "run_name": RUN_NAME,
        "text_model_root": str(TEXT_MODEL_ROOT),
        "audio_model_root": str(AUDIO_MODEL_ROOT),
        "mae_mean": float(metrics_df["val_mae"].mean()),
        "mae_std": float(metrics_df["val_mae"].std()),
        "rmse_mean": float(metrics_df["val_rmse"].mean()),
        "rmse_std": float(metrics_df["val_rmse"].std()),
        "r2_mean": float(metrics_df["val_r2"].mean()),
        "r2_std": float(metrics_df["val_r2"].std()),
        "n_participants": int(len(labeled_df)),
        "k_audio_segments": int(K_AUDIO_SEGMENTS),
        "max_length": int(MAX_LENGTH),
        "epochs": int(EPOCHS),
        "text_lr": float(TEXT_LR),
        "audio_lr": float(AUDIO_LR),
        "fusion_lr": float(FUSION_LR),
    }

    with open(OUT_DIR / "joint_early_fusion_cv_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 80)
    print("=== JOINT EARLY FUSION CV AUDIO H REPEAT2 SUMMARY ===")
    print("=" * 80)
    print(json.dumps(summary, indent=2))

    print(f"\n[OK] Wrote metrics: {metrics_path}")
    print(f"[OK] Wrote OOF predictions: {predictions_path}")
    print(f"[OK] Wrote summary: {OUT_DIR / 'joint_early_fusion_cv_summary.json'}")


if __name__ == "__main__":
    main()
