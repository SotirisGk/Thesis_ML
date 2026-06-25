from __future__ import annotations

from pathlib import Path
import json
import math
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyRegressor


# =========================
# Paths / Config
# =========================

AUDIO_EMB_PATH = Path("models/feature_fusion_v2/audio_oof_embeddings_v2.csv")
TEXT_EMB_PATH = Path("models/feature_fusion_v2/text_oof_embeddings_v2.csv")

OUT_DIR = Path("models/feature_fusion_v2")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_SPLITS = 5
PHQ8_MIN = 0.0
PHQ8_MAX = 24.0

# PLS components to test.
# Must be <= number of training samples and <= number of features.
PLS_COMPONENT_GRID = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20]


# =========================
# Metrics
# =========================

def regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2


def clip_predictions(y_pred):
    y_pred = np.asarray(y_pred).reshape(-1)
    return np.clip(y_pred, PHQ8_MIN, PHQ8_MAX)


def make_metric_row(method: str, fold: int, y_true, y_pred_raw, selected_config=None):
    y_pred_raw = np.asarray(y_pred_raw).reshape(-1)
    y_pred = clip_predictions(y_pred_raw)

    mae, rmse, r2 = regression_metrics(y_true, y_pred)
    raw_mae, raw_rmse, raw_r2 = regression_metrics(y_true, y_pred_raw)

    row = {
        "method": method,
        "fold": fold,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "raw_mae": raw_mae,
        "raw_rmse": raw_rmse,
        "raw_r2": raw_r2,
        "pred_min_raw": float(np.min(y_pred_raw)),
        "pred_max_raw": float(np.max(y_pred_raw)),
        "pred_min_clipped": float(np.min(y_pred)),
        "pred_max_clipped": float(np.max(y_pred)),
    }

    if selected_config:
        row.update(selected_config)

    return row


# =========================
# Load / Merge
# =========================

def load_embeddings():
    audio_df = pd.read_csv(AUDIO_EMB_PATH, dtype={"participant_id": str})
    text_df = pd.read_csv(TEXT_EMB_PATH, dtype={"participant_id": str})

    print("=== Loaded V2 embedding files ===")
    print(f"Audio V2: {AUDIO_EMB_PATH} | shape={audio_df.shape}")
    print(f"Text V2:  {TEXT_EMB_PATH} | shape={text_df.shape}")

    audio_cols = [
        c for c in audio_df.columns
        if c.startswith("audio_emb_mean_") or c.startswith("audio_emb_std_")
    ]
    text_cols = [c for c in text_df.columns if c.startswith("text_emb_mean_")]

    print(f"Audio V2 dim: {len(audio_cols)}")
    print(f"Text V2 dim:  {len(text_cols)}")

    audio_df = audio_df.rename(columns={"phq8": "phq8_audio"})
    text_df = text_df.rename(columns={"phq8": "phq8_text"})

    audio_keep = ["participant_id", "fold", "phq8_audio", "n_segments"] + audio_cols
    text_keep = ["participant_id", "fold", "phq8_text"] + text_cols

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
        print("[ERROR] Label mismatch between audio and text V2 embeddings.")
        print(
            merged.loc[
                mismatch,
                ["participant_id", "fold", "phq8_audio", "phq8_text"],
            ].head()
        )
        raise ValueError("PHQ8 labels do not match.")

    merged = merged.rename(columns={"phq8_audio": "phq8_true"})
    merged = merged.drop(columns=["phq8_text"])

    merged = merged.sort_values(["fold", "participant_id"]).reset_index(drop=True)

    print("\n=== Merged V2 feature dataset ===")
    print(f"Rows: {len(merged)}")
    print(f"Participants: {merged['participant_id'].nunique()}")
    print(f"Audio features: {len(audio_cols)}")
    print(f"Text features: {len(text_cols)}")
    print(f"Total features: {len(audio_cols) + len(text_cols)}")
    print("\nFold counts:")
    print(merged["fold"].value_counts().sort_index())

    return merged, audio_cols, text_cols


# =========================
# Candidate builders
# =========================

def build_pls_candidates(feature_dim: int, prefix: str):
    candidates = []

    valid_components = [
        n for n in PLS_COMPONENT_GRID
        if n <= feature_dim
    ]

    for n_comp in valid_components:
        candidates.append({
            "name": f"{prefix}_pls_components_{n_comp}",
            "model": Pipeline([
                ("scaler", StandardScaler()),
                ("model", PLSRegression(n_components=n_comp)),
            ]),
            "config": {
                "regressor": "pls_regression",
                "n_components": n_comp,
            },
        })

    candidates.append({
        "name": f"{prefix}_dummy_mean",
        "model": DummyRegressor(strategy="mean"),
        "config": {
            "regressor": "dummy_mean",
            "n_components": None,
        },
    })

    return candidates


# =========================
# Inner selection
# =========================

def inner_cv_select_candidate(
    train_pool_df: pd.DataFrame,
    feature_cols: list[str],
    candidates: list[dict],
):
    """
    Inner CV only on the outer training pool.
    Selects candidate by mean inner MAE.
    """

    inner_folds = sorted(train_pool_df["fold"].unique().tolist())
    results = []

    for cand_idx, cand in enumerate(candidates):
        inner_maes = []

        for inner_val_fold in inner_folds:
            inner_train_df = train_pool_df[train_pool_df["fold"] != inner_val_fold].copy()
            inner_val_df = train_pool_df[train_pool_df["fold"] == inner_val_fold].copy()

            X_inner_train = inner_train_df[feature_cols].values.astype(np.float32)
            y_inner_train = inner_train_df["phq8_true"].values.astype(np.float32)

            X_inner_val = inner_val_df[feature_cols].values.astype(np.float32)
            y_inner_val = inner_val_df["phq8_true"].values.astype(np.float32)

            model = clone(cand["model"])

            try:
                model.fit(X_inner_train, y_inner_train)
                pred_raw = model.predict(X_inner_val)
                pred = clip_predictions(pred_raw)
                mae = mean_absolute_error(y_inner_val, pred)
            except Exception as e:
                mae = float("inf")

            inner_maes.append(mae)

        results.append({
            "candidate_idx": cand_idx,
            "candidate_name": cand["name"],
            "inner_mae_mean": float(np.mean(inner_maes)),
            "inner_mae_std": float(np.std(inner_maes)),
            **cand["config"],
        })

    results_df = pd.DataFrame(results).sort_values("inner_mae_mean").reset_index(drop=True)

    best_idx = int(results_df.iloc[0]["candidate_idx"])
    best_candidate = candidates[best_idx]

    return best_candidate, results_df


# =========================
# Outer evaluation
# =========================

def evaluate_method_family(
    df: pd.DataFrame,
    feature_cols: list[str],
    candidates: list[dict],
    method_family_name: str,
):
    metric_rows = []
    prediction_rows = []
    selected_config_rows = []
    inner_search_rows = []

    print("\n" + "=" * 90)
    print(f"Evaluating method family: {method_family_name}")
    print("=" * 90)

    for outer_fold in range(N_SPLITS):
        print("\n" + "-" * 70)
        print(f"Outer fold {outer_fold} | family={method_family_name}")
        print("-" * 70)

        train_pool_df = df[df["fold"] != outer_fold].copy()
        val_df = df[df["fold"] == outer_fold].copy()

        best_candidate, inner_results_df = inner_cv_select_candidate(
            train_pool_df=train_pool_df,
            feature_cols=feature_cols,
            candidates=candidates,
        )

        inner_results_df["method_family"] = method_family_name
        inner_results_df["outer_fold"] = outer_fold
        inner_search_rows.append(inner_results_df)

        print("Selected candidate:")
        print(best_candidate["name"])
        print(
            inner_results_df[
                ["candidate_name", "inner_mae_mean", "inner_mae_std"]
            ].head(5)
        )

        X_train = train_pool_df[feature_cols].values.astype(np.float32)
        y_train = train_pool_df["phq8_true"].values.astype(np.float32)

        X_val = val_df[feature_cols].values.astype(np.float32)
        y_val = val_df["phq8_true"].values.astype(np.float32)

        final_model = clone(best_candidate["model"])
        final_model.fit(X_train, y_train)

        y_pred_raw = final_model.predict(X_val).reshape(-1)
        y_pred = clip_predictions(y_pred_raw)

        selected_config = {
            "selected_candidate": best_candidate["name"],
            **best_candidate["config"],
            "inner_best_mae": float(inner_results_df.iloc[0]["inner_mae_mean"]),
            "inner_best_mae_std": float(inner_results_df.iloc[0]["inner_mae_std"]),
        }

        metric_row = make_metric_row(
            method=method_family_name,
            fold=outer_fold,
            y_true=y_val,
            y_pred_raw=y_pred_raw,
            selected_config=selected_config,
        )
        metric_rows.append(metric_row)

        pred_df = val_df[["participant_id", "fold", "phq8_true"]].copy()
        pred_df["method"] = method_family_name
        pred_df["prediction_raw"] = y_pred_raw
        pred_df["prediction"] = y_pred
        pred_df["selected_candidate"] = best_candidate["name"]
        prediction_rows.append(pred_df)

        selected_config_rows.append({
            "method_family": method_family_name,
            "outer_fold": outer_fold,
            **selected_config,
        })

        print(
            f"OUTER fold={outer_fold} | "
            f"MAE={metric_row['mae']:.4f} | "
            f"RMSE={metric_row['rmse']:.4f} | "
            f"R²={metric_row['r2']:.4f} | "
            f"raw_pred_range=[{metric_row['pred_min_raw']:.2f}, {metric_row['pred_max_raw']:.2f}]"
        )

    metrics_df = pd.DataFrame(metric_rows)
    predictions_df = pd.concat(prediction_rows, ignore_index=True)
    selected_configs_df = pd.DataFrame(selected_config_rows)
    inner_search_df = pd.concat(inner_search_rows, ignore_index=True)

    return metrics_df, predictions_df, selected_configs_df, inner_search_df


def summarize_metrics(metrics_df: pd.DataFrame):
    rows = []

    for method, g in metrics_df.groupby("method"):
        rows.append({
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
        })

    return pd.DataFrame(rows).sort_values("mae_mean").reset_index(drop=True)


# =========================
# Main
# =========================

def main():
    df, audio_cols, text_cols = load_embeddings()

    all_metrics = []
    all_predictions = []
    all_selected_configs = []
    all_inner_search = []

    # Audio-only PLS on audio v2 embeddings
    audio_candidates = build_pls_candidates(
        feature_dim=len(audio_cols),
        prefix="audio_emb_v2",
    )

    audio_metrics, audio_preds, audio_configs, audio_inner = evaluate_method_family(
        df=df,
        feature_cols=audio_cols,
        candidates=audio_candidates,
        method_family_name="audio_emb_v2_pls_nested",
    )

    all_metrics.append(audio_metrics)
    all_predictions.append(audio_preds)
    all_selected_configs.append(audio_configs)
    all_inner_search.append(audio_inner)

    # Text-only PLS on text v2 embeddings
    text_candidates = build_pls_candidates(
        feature_dim=len(text_cols),
        prefix="text_emb_v2",
    )

    text_metrics, text_preds, text_configs, text_inner = evaluate_method_family(
        df=df,
        feature_cols=text_cols,
        candidates=text_candidates,
        method_family_name="text_emb_v2_pls_nested",
    )

    all_metrics.append(text_metrics)
    all_predictions.append(text_preds)
    all_selected_configs.append(text_configs)
    all_inner_search.append(text_inner)

    # Audio + Text PLS on concatenated v2 embeddings
    all_feature_cols = audio_cols + text_cols

    fusion_candidates = build_pls_candidates(
        feature_dim=len(all_feature_cols),
        prefix="audio_text_feature_fusion_v2",
    )

    fusion_metrics, fusion_preds, fusion_configs, fusion_inner = evaluate_method_family(
        df=df,
        feature_cols=all_feature_cols,
        candidates=fusion_candidates,
        method_family_name="audio_text_feature_fusion_v2_pls_nested",
    )

    all_metrics.append(fusion_metrics)
    all_predictions.append(fusion_preds)
    all_selected_configs.append(fusion_configs)
    all_inner_search.append(fusion_inner)

    metrics_df = pd.concat(all_metrics, ignore_index=True)
    predictions_df = pd.concat(all_predictions, ignore_index=True)
    selected_configs_df = pd.concat(all_selected_configs, ignore_index=True)
    inner_search_df = pd.concat(all_inner_search, ignore_index=True)

    summary_df = summarize_metrics(metrics_df)

    metrics_path = OUT_DIR / "feature_fusion_v2_pls_metrics_by_fold.csv"
    summary_path = OUT_DIR / "feature_fusion_v2_pls_summary.csv"
    predictions_path = OUT_DIR / "feature_fusion_v2_pls_predictions.csv"
    selected_configs_path = OUT_DIR / "feature_fusion_v2_pls_selected_configs.csv"
    inner_search_path = OUT_DIR / "feature_fusion_v2_pls_inner_search_results.csv"

    metrics_df.to_csv(metrics_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)
    selected_configs_df.to_csv(selected_configs_path, index=False)
    inner_search_df.to_csv(inner_search_path, index=False)

    print("\n" + "=" * 90)
    print("=== FEATURE-LEVEL FUSION V2 PLS SUMMARY ===")
    print("=" * 90)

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
        ]
    )

    best_method = summary_df.iloc[0]["method"]

    print("\nBest method by MAE:")
    print(best_method)

    summary_json = {
        "best_method_by_mae": best_method,
        "n_participants": int(df["participant_id"].nunique()),
        "n_rows": int(len(df)),
        "audio_feature_dim": int(len(audio_cols)),
        "text_feature_dim": int(len(text_cols)),
        "total_feature_dim": int(len(audio_cols) + len(text_cols)),
        "target_range": [PHQ8_MIN, PHQ8_MAX],
        "pls_component_grid": PLS_COMPONENT_GRID,
        "methods": summary_df.to_dict(orient="records"),
    }

    with open(OUT_DIR / "feature_fusion_v2_pls_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    print(f"\n[OK] Wrote metrics by fold: {metrics_path}")
    print(f"[OK] Wrote summary: {summary_path}")
    print(f"[OK] Wrote predictions: {predictions_path}")
    print(f"[OK] Wrote selected configs: {selected_configs_path}")
    print(f"[OK] Wrote inner search results: {inner_search_path}")
    print(f"[OK] Wrote JSON summary: {OUT_DIR / 'feature_fusion_v2_pls_summary.json'}")


if __name__ == "__main__":
    main()