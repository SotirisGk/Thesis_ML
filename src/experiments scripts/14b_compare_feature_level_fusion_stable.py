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
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.svm import SVR
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor


# =========================
# Paths / Config
# =========================

AUDIO_EMB_PATH = Path("models/feature_fusion/audio_oof_embeddings.csv")
TEXT_EMB_PATH = Path("models/feature_fusion/text_oof_embeddings.csv")

OUT_DIR = Path("models/feature_fusion_stable")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_SPLITS = 5
RANDOM_STATE = 42

PHQ8_MIN = 0.0
PHQ8_MAX = 24.0


# =========================
# Metrics
# =========================

def regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2


def clip_predictions(y_pred):
    return np.clip(y_pred, PHQ8_MIN, PHQ8_MAX)


def make_metric_row(
    method: str,
    fold: int,
    y_true,
    y_pred_raw,
    y_pred_clipped,
    extra: dict | None = None,
):
    raw_mae, raw_rmse, raw_r2 = regression_metrics(y_true, y_pred_raw)
    clipped_mae, clipped_rmse, clipped_r2 = regression_metrics(y_true, y_pred_clipped)

    row = {
        "method": method,
        "fold": fold,

        "mae": clipped_mae,
        "rmse": clipped_rmse,
        "r2": clipped_r2,

        "raw_mae": raw_mae,
        "raw_rmse": raw_rmse,
        "raw_r2": raw_r2,

        "pred_min_raw": float(np.min(y_pred_raw)),
        "pred_max_raw": float(np.max(y_pred_raw)),
        "pred_min_clipped": float(np.min(y_pred_clipped)),
        "pred_max_clipped": float(np.max(y_pred_clipped)),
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

    audio_df = audio_df.rename(columns={"phq8": "phq8_audio"})
    text_df = text_df.rename(columns={"phq8": "phq8_text"})

    audio_keep = ["participant_id", "fold", "phq8_audio", "n_segments"] + audio_emb_cols
    text_keep = ["participant_id", "fold", "phq8_text"] + text_emb_cols

    audio_df = audio_df[audio_keep].copy()
    text_df = text_df[text_keep].copy()

    merged = audio_df.merge(
        text_df,
        on=["participant_id", "fold"],
        how="inner",
    )

    merged["phq8_audio"] = merged["phq8_audio"].astype(float)
    merged["phq8_text"] = merged["phq8_text"].astype(float)

    mismatch = np.abs(merged["phq8_audio"] - merged["phq8_text"]) > 1e-6
    if mismatch.any():
        print("[ERROR] Label mismatch between audio/text embeddings.")
        print(
            merged.loc[
                mismatch,
                ["participant_id", "fold", "phq8_audio", "phq8_text"],
            ].head()
        )
        raise ValueError("PHQ8 labels do not match across embedding files.")

    merged = merged.rename(columns={"phq8_audio": "phq8_true"})
    merged = merged.drop(columns=["phq8_text"])

    merged = merged.sort_values(["fold", "participant_id"]).reset_index(drop=True)

    audio_emb_cols = [c for c in merged.columns if c.startswith("audio_emb_")]
    text_emb_cols = [c for c in merged.columns if c.startswith("text_emb_")]
    all_emb_cols = audio_emb_cols + text_emb_cols

    print("\n=== Merged feature-level dataset ===")
    print(f"Shape: {merged.shape}")
    print(f"Participants: {merged['participant_id'].nunique()}")
    print(f"Audio feature dim: {len(audio_emb_cols)}")
    print(f"Text feature dim: {len(text_emb_cols)}")
    print(f"Total feature dim: {len(all_emb_cols)}")
    print("\nFold counts:")
    print(merged["fold"].value_counts().sort_index())

    merged_path = OUT_DIR / "merged_feature_embeddings.csv"
    merged.to_csv(merged_path, index=False)
    print(f"\n[OK] Wrote merged feature embeddings: {merged_path}")

    return merged, audio_emb_cols, text_emb_cols, all_emb_cols


# =========================
# Model definitions
# =========================

def make_pipeline(model, use_pca: bool = False, pca_components: int | None = None):
    steps = [
        ("var", VarianceThreshold()),
        ("scaler", StandardScaler()),
    ]

    if use_pca:
        if pca_components is None:
            raise ValueError("pca_components must be set when use_pca=True")
        steps.append(("pca", PCA(n_components=pca_components, random_state=RANDOM_STATE)))

    steps.append(("model", model))

    return Pipeline(steps)


def build_stable_models():
    """
    Stable models για high-dimensional embeddings + small dataset.

    Τα πιο επιθετικά models αφαιρέθηκαν, γιατί στο προηγούμενο run
    έδιναν τεράστιες εκτός-κλίμακας προβλέψεις.
    """

    models = {
        # Baseline: προβλέπει τον μέσο όρο του training fold
        "dummy_mean": Pipeline([
            ("model", DummyRegressor(strategy="mean")),
        ]),

        # Strong Ridge χωρίς PCA
        "ridge_alpha_100": make_pipeline(Ridge(alpha=100.0)),
        "ridge_alpha_500": make_pipeline(Ridge(alpha=500.0)),
        "ridge_alpha_1000": make_pipeline(Ridge(alpha=1000.0)),

        # ElasticNet με αρκετό regularization
        "elasticnet_alpha_1_l1_0_5": make_pipeline(
            ElasticNet(
                alpha=1.0,
                l1_ratio=0.5,
                max_iter=50000,
                random_state=RANDOM_STATE,
            )
        ),
        "elasticnet_alpha_5_l1_0_5": make_pipeline(
            ElasticNet(
                alpha=5.0,
                l1_ratio=0.5,
                max_iter=50000,
                random_state=RANDOM_STATE,
            )
        ),
        "elasticnet_alpha_10_l1_0_5": make_pipeline(
            ElasticNet(
                alpha=10.0,
                l1_ratio=0.5,
                max_iter=50000,
                random_state=RANDOM_STATE,
            )
        ),

        # PCA + Ridge: πιο ασφαλές για πολλά embeddings
        "pca8_ridge_alpha_100": make_pipeline(
            Ridge(alpha=100.0),
            use_pca=True,
            pca_components=8,
        ),
        "pca16_ridge_alpha_100": make_pipeline(
            Ridge(alpha=100.0),
            use_pca=True,
            pca_components=16,
        ),
        "pca32_ridge_alpha_100": make_pipeline(
            Ridge(alpha=100.0),
            use_pca=True,
            pca_components=32,
        ),

        "pca8_ridge_alpha_500": make_pipeline(
            Ridge(alpha=500.0),
            use_pca=True,
            pca_components=8,
        ),
        "pca16_ridge_alpha_500": make_pipeline(
            Ridge(alpha=500.0),
            use_pca=True,
            pca_components=16,
        ),
        "pca32_ridge_alpha_500": make_pipeline(
            Ridge(alpha=500.0),
            use_pca=True,
            pca_components=32,
        ),

        # PCA + ElasticNet
        "pca8_elasticnet_alpha_1": make_pipeline(
            ElasticNet(
                alpha=1.0,
                l1_ratio=0.5,
                max_iter=50000,
                random_state=RANDOM_STATE,
            ),
            use_pca=True,
            pca_components=8,
        ),
        "pca16_elasticnet_alpha_1": make_pipeline(
            ElasticNet(
                alpha=1.0,
                l1_ratio=0.5,
                max_iter=50000,
                random_state=RANDOM_STATE,
            ),
            use_pca=True,
            pca_components=16,
        ),

        # Πολύ συντηρητικό SVR
        "pca8_svr_linear_C_0_01": make_pipeline(
            SVR(kernel="linear", C=0.01, epsilon=1.0),
            use_pca=True,
            pca_components=8,
        ),
        "pca16_svr_linear_C_0_01": make_pipeline(
            SVR(kernel="linear", C=0.01, epsilon=1.0),
            use_pca=True,
            pca_components=16,
        ),
    }

    return models


# =========================
# Evaluation
# =========================

def evaluate_models(
    df: pd.DataFrame,
    feature_cols: list[str],
    method_prefix: str,
):
    metric_rows = []
    prediction_rows = []

    models = build_stable_models()

    for base_method_name, model in models.items():
        method_name = f"{method_prefix}_{base_method_name}"

        print("\n" + "=" * 80)
        print(f"Evaluating: {method_name}")
        print("=" * 80)

        for fold in range(N_SPLITS):
            train_df = df[df["fold"] != fold].copy()
            val_df = df[df["fold"] == fold].copy()

            X_train = train_df[feature_cols].values.astype(np.float32)
            y_train = train_df["phq8_true"].values.astype(np.float32)

            X_val = val_df[feature_cols].values.astype(np.float32)
            y_val = val_df["phq8_true"].values.astype(np.float32)

            model.fit(X_train, y_train)

            y_pred_raw = model.predict(X_val)
            y_pred_clipped = clip_predictions(y_pred_raw)

            row = make_metric_row(
                method=method_name,
                fold=fold,
                y_true=y_val,
                y_pred_raw=y_pred_raw,
                y_pred_clipped=y_pred_clipped,
            )
            metric_rows.append(row)

            pred_df = val_df[["participant_id", "fold", "phq8_true"]].copy()
            pred_df["method"] = method_name
            pred_df["prediction_raw"] = y_pred_raw
            pred_df["prediction"] = y_pred_clipped
            prediction_rows.append(pred_df)

            print(
                f"fold={fold} | "
                f"MAE={row['mae']:.4f} | "
                f"RMSE={row['rmse']:.4f} | "
                f"R²={row['r2']:.4f} | "
                f"raw_pred_range=[{row['pred_min_raw']:.2f}, {row['pred_max_raw']:.2f}]"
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

                "raw_mae_mean": g["raw_mae"].mean(),
                "raw_rmse_mean": g["raw_rmse"].mean(),
                "raw_r2_mean": g["raw_r2"].mean(),

                "pred_min_raw_min": g["pred_min_raw"].min(),
                "pred_max_raw_max": g["pred_max_raw"].max(),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df = summary_df.sort_values("mae_mean").reset_index(drop=True)

    return summary_df


# =========================
# Main
# =========================

def main():
    df, audio_emb_cols, text_emb_cols, all_emb_cols = load_feature_embeddings()

    all_metrics = []
    all_predictions = []

    # Main feature-level fusion: audio + text embeddings
    fusion_metrics, fusion_preds = evaluate_models(
        df=df,
        feature_cols=all_emb_cols,
        method_prefix="audio_text",
    )
    all_metrics.append(fusion_metrics)
    all_predictions.append(fusion_preds)

    # Diagnostic 1: audio embeddings only
    audio_metrics, audio_preds = evaluate_models(
        df=df,
        feature_cols=audio_emb_cols,
        method_prefix="audio_emb_only",
    )
    all_metrics.append(audio_metrics)
    all_predictions.append(audio_preds)

    # Diagnostic 2: text embeddings only
    text_metrics, text_preds = evaluate_models(
        df=df,
        feature_cols=text_emb_cols,
        method_prefix="text_emb_only",
    )
    all_metrics.append(text_metrics)
    all_predictions.append(text_preds)

    metrics_df = pd.concat(all_metrics, ignore_index=True)
    predictions_df = pd.concat(all_predictions, ignore_index=True)

    summary_df = summarize_metrics(metrics_df)

    metrics_path = OUT_DIR / "feature_fusion_stable_metrics_by_fold.csv"
    summary_path = OUT_DIR / "feature_fusion_stable_summary.csv"
    predictions_path = OUT_DIR / "feature_fusion_stable_predictions.csv"

    metrics_df.to_csv(metrics_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)

    print("\n" + "=" * 80)
    print("=== STABLE FEATURE-LEVEL FUSION SUMMARY ===")
    print("=" * 80)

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
                "raw_mae_mean",
                "pred_min_raw_min",
                "pred_max_raw_max",
            ]
        ].head(30)
    )

    best_method = summary_df.iloc[0]["method"]

    print("\nBest method by clipped MAE:")
    print(best_method)

    summary_json = {
        "best_method_by_mae": best_method,
        "n_participants": int(df["participant_id"].nunique()),
        "n_rows": int(len(df)),
        "audio_embedding_dim": int(len(audio_emb_cols)),
        "text_embedding_dim": int(len(text_emb_cols)),
        "total_feature_dim": int(len(all_emb_cols)),
        "target_range": [PHQ8_MIN, PHQ8_MAX],
        "methods": summary_df.to_dict(orient="records"),
    }

    with open(OUT_DIR / "feature_fusion_stable_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    print(f"\n[OK] Wrote metrics by fold: {metrics_path}")
    print(f"[OK] Wrote summary: {summary_path}")
    print(f"[OK] Wrote predictions: {predictions_path}")
    print(f"[OK] Wrote JSON summary: {OUT_DIR / 'feature_fusion_stable_summary.json'}")


if __name__ == "__main__":
    main()