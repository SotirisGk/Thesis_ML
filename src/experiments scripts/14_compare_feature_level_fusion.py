from __future__ import annotations

from pathlib import Path
import json
import math
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import Ridge, ElasticNet, HuberRegressor, LinearRegression
from sklearn.svm import SVR
from sklearn.decomposition import PCA


# =========================
# Paths / Config
# =========================

AUDIO_EMB_PATH = Path("models/feature_fusion/audio_oof_embeddings.csv")
TEXT_EMB_PATH = Path("models/feature_fusion/text_oof_embeddings.csv")

OUT_DIR = Path("models/feature_fusion")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_SPLITS = 5
RANDOM_STATE = 42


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
# Load / Merge embeddings
# =========================

def load_feature_embeddings():
    audio_df = pd.read_csv(AUDIO_EMB_PATH, dtype={"participant_id": str})
    text_df = pd.read_csv(TEXT_EMB_PATH, dtype={"participant_id": str})

    print("=== Loaded embedding files ===")
    print(f"Audio embeddings: {AUDIO_EMB_PATH} | shape={audio_df.shape}")
    print(f"Text embeddings:  {TEXT_EMB_PATH} | shape={text_df.shape}")

    audio_emb_cols = [c for c in audio_df.columns if c.startswith("audio_emb_")]
    text_emb_cols = [c for c in text_df.columns if c.startswith("text_emb_")]

    print(f"Audio embedding dim: {len(audio_emb_cols)}")
    print(f"Text embedding dim:  {len(text_emb_cols)}")

    # Normalize label column names before merge
    audio_df = audio_df.rename(columns={"phq8": "phq8_audio"})
    text_df = text_df.rename(columns={"phq8": "phq8_text"})

    # Keep useful columns
    audio_keep = ["participant_id", "fold", "phq8_audio", "n_segments"] + audio_emb_cols
    text_keep = ["participant_id", "fold", "phq8_text"] + text_emb_cols

    audio_df = audio_df[audio_keep].copy()
    text_df = text_df[text_keep].copy()

    merged = audio_df.merge(
        text_df,
        on=["participant_id", "fold"],
        how="inner",
    )

    # Check label consistency
    merged["phq8_audio"] = merged["phq8_audio"].astype(float)
    merged["phq8_text"] = merged["phq8_text"].astype(float)

    mismatch = np.abs(merged["phq8_audio"] - merged["phq8_text"]) > 1e-6
    if mismatch.any():
        print("[ERROR] Label mismatch between audio/text embeddings.")
        print(merged.loc[mismatch, ["participant_id", "fold", "phq8_audio", "phq8_text"]].head())
        raise ValueError("PHQ8 labels do not match across embedding files.")

    merged = merged.rename(columns={"phq8_audio": "phq8_true"})
    merged = merged.drop(columns=["phq8_text"])

    feature_cols = audio_emb_cols + text_emb_cols

    merged = merged.sort_values(["fold", "participant_id"]).reset_index(drop=True)

    print("\n=== Merged feature-level dataset ===")
    print(f"Shape: {merged.shape}")
    print(f"Participants: {merged['participant_id'].nunique()}")
    print(f"Feature dim: {len(feature_cols)}")
    print("\nFold counts:")
    print(merged["fold"].value_counts().sort_index())

    merged_path = OUT_DIR / "merged_feature_embeddings.csv"
    merged.to_csv(merged_path, index=False)
    print(f"\n[OK] Wrote merged feature embeddings: {merged_path}")

    return merged, audio_emb_cols, text_emb_cols, feature_cols


# =========================
# Model definitions
# =========================

def build_models(n_features: int):
    """
    Όλα τα models μπαίνουν σε Pipeline:
    - VarianceThreshold: αφαιρεί constant features
    - StandardScaler: απαραίτητο για Ridge/ElasticNet/SVR/Huber
    - optional PCA: μειώνει διάσταση για σταθερότητα
    """

    # PCA components must be <= number of train samples.
    # Με 142 participants και 5 folds, train samples περίπου 113.
    # Άρα 32/64 είναι ασφαλείς τιμές.
    models = {
        "ridge_alpha_1": Pipeline([
            ("var", VarianceThreshold()),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]),

        "ridge_alpha_10": Pipeline([
            ("var", VarianceThreshold()),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10.0)),
        ]),

        "ridge_alpha_100": Pipeline([
            ("var", VarianceThreshold()),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=100.0)),
        ]),

        "elasticnet_alpha_0_1": Pipeline([
            ("var", VarianceThreshold()),
            ("scaler", StandardScaler()),
            ("model", ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=20000, random_state=RANDOM_STATE)),
        ]),

        "elasticnet_alpha_1": Pipeline([
            ("var", VarianceThreshold()),
            ("scaler", StandardScaler()),
            ("model", ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=20000, random_state=RANDOM_STATE)),
        ]),

        "huber": Pipeline([
            ("var", VarianceThreshold()),
            ("scaler", StandardScaler()),
            ("model", HuberRegressor(epsilon=1.35, alpha=0.0001, max_iter=1000)),
        ]),

        "svr_linear_C_0_1": Pipeline([
            ("var", VarianceThreshold()),
            ("scaler", StandardScaler()),
            ("model", SVR(kernel="linear", C=0.1, epsilon=0.5)),
        ]),

        "svr_linear_C_1": Pipeline([
            ("var", VarianceThreshold()),
            ("scaler", StandardScaler()),
            ("model", SVR(kernel="linear", C=1.0, epsilon=0.5)),
        ]),

        "pca32_ridge_alpha_10": Pipeline([
            ("var", VarianceThreshold()),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=32, random_state=RANDOM_STATE)),
            ("model", Ridge(alpha=10.0)),
        ]),

        "pca64_ridge_alpha_10": Pipeline([
            ("var", VarianceThreshold()),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=64, random_state=RANDOM_STATE)),
            ("model", Ridge(alpha=10.0)),
        ]),

        "pca32_svr_linear_C_1": Pipeline([
            ("var", VarianceThreshold()),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=32, random_state=RANDOM_STATE)),
            ("model", SVR(kernel="linear", C=1.0, epsilon=0.5)),
        ]),
    }

    return models


# =========================
# Evaluation
# =========================

def evaluate_feature_fusion(df: pd.DataFrame, feature_cols: list[str]):
    metric_rows = []
    prediction_rows = []

    X_all = df[feature_cols].values.astype(np.float32)
    y_all = df["phq8_true"].values.astype(np.float32)

    models = build_models(n_features=len(feature_cols))

    for method_name, model in models.items():
        print("\n" + "=" * 70)
        print(f"Evaluating method: {method_name}")
        print("=" * 70)

        for fold in range(N_SPLITS):
            train_mask = df["fold"].values != fold
            val_mask = df["fold"].values == fold

            train_df = df.loc[train_mask].copy()
            val_df = df.loc[val_mask].copy()

            X_train = train_df[feature_cols].values.astype(np.float32)
            y_train = train_df["phq8_true"].values.astype(np.float32)

            X_val = val_df[feature_cols].values.astype(np.float32)
            y_val = val_df["phq8_true"].values.astype(np.float32)

            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)

            row = make_metric_row(method_name, fold, y_val, y_pred)
            metric_rows.append(row)

            pred_df = val_df[["participant_id", "fold", "phq8_true"]].copy()
            pred_df["method"] = method_name
            pred_df["prediction"] = y_pred
            prediction_rows.append(pred_df)

            print(
                f"fold={fold} | "
                f"MAE={row['mae']:.4f} | "
                f"RMSE={row['rmse']:.4f} | "
                f"R²={row['r2']:.4f}"
            )

    metrics_df = pd.DataFrame(metric_rows)
    predictions_df = pd.concat(prediction_rows, ignore_index=True)

    return metrics_df, predictions_df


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
    summary_df = summary_df.sort_values("mae_mean").reset_index(drop=True)

    return summary_df


# =========================
# Optional unimodal feature-level checks
# =========================

def evaluate_feature_subset(df: pd.DataFrame, feature_cols: list[str], prefix_name: str):
    """
    Προαιρετικό diagnostic:
    αξιολογεί μόνο audio embeddings ή μόνο text embeddings
    με Ridge, ώστε να δούμε ποιο embedding set είναι χρήσιμο.
    """
    metric_rows = []
    prediction_rows = []

    model = Pipeline([
        ("var", VarianceThreshold()),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=10.0)),
    ])

    method_name = f"{prefix_name}_embedding_ridge_alpha_10"

    print("\n" + "=" * 70)
    print(f"Diagnostic: {method_name}")
    print("=" * 70)

    for fold in range(N_SPLITS):
        train_df = df[df["fold"] != fold].copy()
        val_df = df[df["fold"] == fold].copy()

        X_train = train_df[feature_cols].values.astype(np.float32)
        y_train = train_df["phq8_true"].values.astype(np.float32)

        X_val = val_df[feature_cols].values.astype(np.float32)
        y_val = val_df["phq8_true"].values.astype(np.float32)

        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        row = make_metric_row(method_name, fold, y_val, y_pred)
        metric_rows.append(row)

        pred_df = val_df[["participant_id", "fold", "phq8_true"]].copy()
        pred_df["method"] = method_name
        pred_df["prediction"] = y_pred
        prediction_rows.append(pred_df)

        print(
            f"fold={fold} | "
            f"MAE={row['mae']:.4f} | "
            f"RMSE={row['rmse']:.4f} | "
            f"R²={row['r2']:.4f}"
        )

    return pd.DataFrame(metric_rows), pd.concat(prediction_rows, ignore_index=True)


# =========================
# Main
# =========================

def main():
    df, audio_emb_cols, text_emb_cols, feature_cols = load_feature_embeddings()

    # Main feature-level fusion: audio + text embeddings
    metrics_df, predictions_df = evaluate_feature_fusion(df, feature_cols)

    # Diagnostics: audio embeddings only / text embeddings only
    audio_metrics_df, audio_preds_df = evaluate_feature_subset(
        df=df,
        feature_cols=audio_emb_cols,
        prefix_name="audio_only",
    )

    text_metrics_df, text_preds_df = evaluate_feature_subset(
        df=df,
        feature_cols=text_emb_cols,
        prefix_name="text_only",
    )

    metrics_df = pd.concat(
        [metrics_df, audio_metrics_df, text_metrics_df],
        ignore_index=True,
    )

    predictions_df = pd.concat(
        [predictions_df, audio_preds_df, text_preds_df],
        ignore_index=True,
    )

    summary_df = summarize_metrics(metrics_df)

    metrics_path = OUT_DIR / "feature_fusion_metrics_by_fold.csv"
    summary_path = OUT_DIR / "feature_fusion_summary.csv"
    predictions_path = OUT_DIR / "feature_fusion_predictions.csv"

    metrics_df.to_csv(metrics_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)

    print("\n" + "=" * 70)
    print("=== FEATURE-LEVEL FUSION SUMMARY ===")
    print("=" * 70)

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

    summary_json = {
        "best_method_by_mae": best_method,
        "n_participants": int(df["participant_id"].nunique()),
        "n_rows": int(len(df)),
        "audio_embedding_dim": int(len(audio_emb_cols)),
        "text_embedding_dim": int(len(text_emb_cols)),
        "total_feature_dim": int(len(feature_cols)),
        "methods": summary_df.to_dict(orient="records"),
    }

    with open(OUT_DIR / "feature_fusion_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    print(f"\n[OK] Wrote metrics by fold: {metrics_path}")
    print(f"[OK] Wrote summary: {summary_path}")
    print(f"[OK] Wrote predictions: {predictions_path}")
    print(f"[OK] Wrote JSON summary: {OUT_DIR / 'feature_fusion_summary.json'}")


if __name__ == "__main__":
    main()