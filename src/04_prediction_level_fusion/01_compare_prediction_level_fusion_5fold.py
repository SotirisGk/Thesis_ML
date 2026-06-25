from __future__ import annotations

from pathlib import Path
import json
import math
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge


# =========================
# Paths / Config
# =========================

AUDIO_PRED_PATH = Path("models/audio_5fold_cv_enhanced_cnn_H_repeat2/cv_val_predictions_audio.csv")
TEXT_PRED_PATH = Path("models/text_model/text_5fold_cv_longformer_F/cv_val_predictions_text.csv")
FOLDS_PATH = Path("data/processed/fusion_folds.csv")

OUT_DIR = Path("models/fusion_cv5_comparison_audio_H_repeat2")

N_SPLITS = 5

# Για weighted fusion:
# fusion_pred = w_text * text_pred + (1 - w_text) * audio_pred
WEIGHT_GRID = np.arange(0.0, 1.01, 0.05)


# =========================
# Metrics
# =========================

def regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2


def make_metric_row(method: str, fold: int, y_true, y_pred, extra: dict | None = None):
    mae, rmse, r2 = regression_metrics(y_true, y_pred)

    row = {
        "method": method,
        "fold": fold,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
    }

    if extra:
        row.update(extra)

    return row


# =========================
# Load / Merge OOF predictions
# =========================

def load_predictions():
    audio_df = pd.read_csv(AUDIO_PRED_PATH, dtype={"participant_id": str})
    text_df = pd.read_csv(TEXT_PRED_PATH, dtype={"participant_id": str})
    folds_df = pd.read_csv(FOLDS_PATH, dtype={"participant_id": str})

    print("=== Loaded files ===")
    print(f"Audio predictions: {AUDIO_PRED_PATH} | shape={audio_df.shape}")
    print(f"Text predictions:  {TEXT_PRED_PATH} | shape={text_df.shape}")
    print(f"Folds:             {FOLDS_PATH} | shape={folds_df.shape}")

    print("\nAudio columns:", list(audio_df.columns))
    print("Text columns:", list(text_df.columns))
    print("Folds columns:", list(folds_df.columns))

    # Normalize audio columns
    # Expected audio columns:
    # participant_id, y_true, y_pred_audio, fold
    if "y_true" in audio_df.columns:
        audio_df = audio_df.rename(columns={"y_true": "phq8_true_audio"})

    if "phq8_true" in audio_df.columns:
        audio_df = audio_df.rename(columns={"phq8_true": "phq8_true_audio"})

    # Normalize text columns
    # Expected text columns:
    # participant_id, fold, phq8_true, phq8_pred_text
    if "phq8_true" in text_df.columns:
        text_df = text_df.rename(columns={"phq8_true": "phq8_true_text"})

    # Keep required columns only
    audio_keep = ["participant_id", "phq8_true_audio", "y_pred_audio"]
    if "fold" in audio_df.columns:
        audio_keep.append("fold")

    text_keep = ["participant_id", "phq8_true_text", "phq8_pred_text"]
    if "fold" in text_df.columns:
        text_keep.append("fold")

    audio_df = audio_df[audio_keep].copy()
    text_df = text_df[text_keep].copy()

    # Merge audio + text
    merged = audio_df.merge(
        text_df,
        on="participant_id",
        how="inner",
        suffixes=("_audio", "_text"),
    )

    # Attach authoritative fold assignment from fusion_folds.csv
    merged = merged.merge(
        folds_df[["participant_id", "phq8", "fold"]],
        on="participant_id",
        how="inner",
    )

    # Check label consistency
    merged["phq8_true_audio"] = merged["phq8_true_audio"].astype(float)
    merged["phq8_true_text"] = merged["phq8_true_text"].astype(float)
    merged["phq8"] = merged["phq8"].astype(float)

    audio_mismatch = np.abs(merged["phq8_true_audio"] - merged["phq8"]) > 1e-6
    text_mismatch = np.abs(merged["phq8_true_text"] - merged["phq8"]) > 1e-6

    if audio_mismatch.any() or text_mismatch.any():
        print("[ERROR] Label mismatch detected.")
        print(merged.loc[audio_mismatch | text_mismatch].head())
        raise ValueError("PHQ8 labels do not match across prediction files.")

    merged = merged.rename(columns={"phq8": "phq8_true"})

    merged = merged[
        [
            "participant_id",
            "fold",
            "phq8_true",
            "phq8_pred_text",
            "y_pred_audio",
        ]
    ].copy()

    merged = merged.sort_values(["fold", "participant_id"]).reset_index(drop=True)

    print("\n=== Merged OOF predictions ===")
    print(f"Shape: {merged.shape}")
    print(f"Participants: {merged['participant_id'].nunique()}")
    print("\nFold counts:")
    print(merged["fold"].value_counts().sort_index())

    return merged


# =========================
# Fusion methods
# =========================

def evaluate_audio_only(df: pd.DataFrame):
    rows = []
    preds = []

    for fold in range(N_SPLITS):
        val_df = df[df["fold"] == fold].copy()
        y_true = val_df["phq8_true"].values
        y_pred = val_df["y_pred_audio"].values

        rows.append(make_metric_row("audio_only", fold, y_true, y_pred))

        tmp = val_df[["participant_id", "fold", "phq8_true"]].copy()
        tmp["method"] = "audio_only"
        tmp["prediction"] = y_pred
        preds.append(tmp)

    return rows, preds


def evaluate_text_only(df: pd.DataFrame):
    rows = []
    preds = []

    for fold in range(N_SPLITS):
        val_df = df[df["fold"] == fold].copy()
        y_true = val_df["phq8_true"].values
        y_pred = val_df["phq8_pred_text"].values

        rows.append(make_metric_row("text_only", fold, y_true, y_pred))

        tmp = val_df[["participant_id", "fold", "phq8_true"]].copy()
        tmp["method"] = "text_only"
        tmp["prediction"] = y_pred
        preds.append(tmp)

    return rows, preds


def evaluate_simple_average(df: pd.DataFrame):
    rows = []
    preds = []

    for fold in range(N_SPLITS):
        val_df = df[df["fold"] == fold].copy()
        y_true = val_df["phq8_true"].values

        y_pred = 0.5 * val_df["phq8_pred_text"].values + 0.5 * val_df["y_pred_audio"].values

        rows.append(
            make_metric_row(
                "simple_average",
                fold,
                y_true,
                y_pred,
                extra={"w_text": 0.5, "w_audio": 0.5},
            )
        )

        tmp = val_df[["participant_id", "fold", "phq8_true"]].copy()
        tmp["method"] = "simple_average"
        tmp["prediction"] = y_pred
        tmp["w_text"] = 0.5
        tmp["w_audio"] = 0.5
        preds.append(tmp)

    return rows, preds


def find_best_weight_on_train(train_df: pd.DataFrame):
    y_true = train_df["phq8_true"].values
    text_pred = train_df["phq8_pred_text"].values
    audio_pred = train_df["y_pred_audio"].values

    best_w = None
    best_mae = float("inf")

    for w_text in WEIGHT_GRID:
        pred = w_text * text_pred + (1.0 - w_text) * audio_pred
        mae = mean_absolute_error(y_true, pred)

        if mae < best_mae:
            best_mae = mae
            best_w = float(w_text)

    return best_w, best_mae


def evaluate_weighted_average_nested(df: pd.DataFrame):
    """
    Για κάθε fold:
    - βρίσκουμε το καλύτερο weight μόνο στα άλλα folds
    - το εφαρμόζουμε στο τρέχον validation fold

    Έτσι αποφεύγουμε να διαλέξουμε βάρος πάνω στο ίδιο validation fold.
    """
    rows = []
    preds = []

    for fold in range(N_SPLITS):
        train_df = df[df["fold"] != fold].copy()
        val_df = df[df["fold"] == fold].copy()

        best_w_text, train_mae = find_best_weight_on_train(train_df)
        best_w_audio = 1.0 - best_w_text

        y_true = val_df["phq8_true"].values
        y_pred = (
            best_w_text * val_df["phq8_pred_text"].values
            + best_w_audio * val_df["y_pred_audio"].values
        )

        rows.append(
            make_metric_row(
                "weighted_average_nested",
                fold,
                y_true,
                y_pred,
                extra={
                    "w_text": best_w_text,
                    "w_audio": best_w_audio,
                    "train_mae_for_selected_weight": train_mae,
                },
            )
        )

        tmp = val_df[["participant_id", "fold", "phq8_true"]].copy()
        tmp["method"] = "weighted_average_nested"
        tmp["prediction"] = y_pred
        tmp["w_text"] = best_w_text
        tmp["w_audio"] = best_w_audio
        preds.append(tmp)

    return rows, preds


def evaluate_learned_fusion(df: pd.DataFrame, model_name: str):
    """
    Learned fusion με nested fold λογική:
    - train fusion regressor στα OOF predictions των άλλων folds
    - evaluate στο τρέχον fold

    Features:
    [text_pred, audio_pred]
    """
    rows = []
    preds = []

    for fold in range(N_SPLITS):
        train_df = df[df["fold"] != fold].copy()
        val_df = df[df["fold"] == fold].copy()

        X_train = train_df[["phq8_pred_text", "y_pred_audio"]].values
        y_train = train_df["phq8_true"].values

        X_val = val_df[["phq8_pred_text", "y_pred_audio"]].values
        y_val = val_df["phq8_true"].values

        if model_name == "linear_regression":
            model = LinearRegression()
        elif model_name == "ridge_regression":
            model = Ridge(alpha=1.0)
        else:
            raise ValueError(f"Unknown learned fusion model: {model_name}")

        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        extra = {
            "coef_text": float(model.coef_[0]),
            "coef_audio": float(model.coef_[1]),
            "intercept": float(model.intercept_),
        }

        rows.append(make_metric_row(model_name, fold, y_val, y_pred, extra=extra))

        tmp = val_df[["participant_id", "fold", "phq8_true"]].copy()
        tmp["method"] = model_name
        tmp["prediction"] = y_pred
        tmp["coef_text"] = float(model.coef_[0])
        tmp["coef_audio"] = float(model.coef_[1])
        tmp["intercept"] = float(model.intercept_)
        preds.append(tmp)

    return rows, preds


# =========================
# Summary
# =========================

def summarize_metrics(metrics_df: pd.DataFrame):
    summary_rows = []

    for method, g in metrics_df.groupby("method"):
        summary_rows.append(
            {
                "method": method,
                "mae_mean": g["mae"].mean(),
                "mae_std": g["mae"].std(),
                "rmse_mean": g["rmse"].mean(),
                "rmse_std": g["rmse"].std(),
                "r2_mean": g["r2"].mean(),
                "r2_std": g["r2"].std(),
            }
        )

    summary_df = pd.DataFrame(summary_rows)

    # Primary sorting by MAE
    summary_df = summary_df.sort_values("mae_mean").reset_index(drop=True)

    return summary_df


# =========================
# Main
# =========================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_predictions()

    merged_path = OUT_DIR / "merged_oof_predictions.csv"
    df.to_csv(merged_path, index=False)
    print(f"\n[OK] Wrote merged OOF predictions: {merged_path}")

    all_metric_rows = []
    all_prediction_rows = []

    methods = [
        evaluate_audio_only,
        evaluate_text_only,
        evaluate_simple_average,
        evaluate_weighted_average_nested,
    ]

    for method_fn in methods:
        metric_rows, pred_rows = method_fn(df)
        all_metric_rows.extend(metric_rows)
        all_prediction_rows.extend(pred_rows)

    for learned_method in ["linear_regression", "ridge_regression"]:
        metric_rows, pred_rows = evaluate_learned_fusion(df, learned_method)
        all_metric_rows.extend(metric_rows)
        all_prediction_rows.extend(pred_rows)

    metrics_df = pd.DataFrame(all_metric_rows)
    predictions_df = pd.concat(all_prediction_rows, ignore_index=True)

    summary_df = summarize_metrics(metrics_df)

    metrics_path = OUT_DIR / "fusion_metrics_by_fold.csv"
    summary_path = OUT_DIR / "fusion_summary.csv"
    predictions_path = OUT_DIR / "fusion_predictions_by_method.csv"

    metrics_df.to_csv(metrics_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)

    print("\n" + "=" * 70)
    print("=== FUSION SUMMARY ===")
    print("=" * 70)

    print("\nMetrics by method:")
    print(
        summary_df[
            [
                "method",
                "mae_mean",
                "mae_std",
                "rmse_mean",
                "rmse_std",
                "r2_mean",
                "r2_std",
            ]
        ]
    )

    best_method = summary_df.iloc[0]["method"]

    print("\nBest method by MAE:")
    print(best_method)

    print(f"\n[OK] Wrote metrics by fold: {metrics_path}")
    print(f"[OK] Wrote summary: {summary_path}")
    print(f"[OK] Wrote predictions by method: {predictions_path}")

    # JSON summary too
    summary_json = {
        "best_method_by_mae": best_method,
        "methods": summary_df.to_dict(orient="records"),
    }

    with open(OUT_DIR / "fusion_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    print(f"[OK] Wrote JSON summary: {OUT_DIR / 'fusion_summary.json'}")


if __name__ == "__main__":
    main()