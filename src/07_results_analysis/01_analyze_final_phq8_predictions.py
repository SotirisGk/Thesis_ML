from __future__ import annotations

from pathlib import Path
import math
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =========================
# Paths / Config
# =========================

FUSION_PRED_PATH = Path("models/fusion_cv5_comparison_audio_H_repeat2/fusion_predictions_by_method.csv")

FEATURE_FUSION_PRED_PATH = Path(
    "models/feature_fusion_v2_audio_H_repeat2/feature_fusion_v2_predictions.csv"
)

JOINT_PRED_PATH = Path(
    "models/early_fusion_joint/joint_early_fusion_full_ft_cv_audio_H_repeat2/joint_early_fusion_oof_predictions.csv"
)

OUT_DIR = Path("models/phq8_prediction_analysis_audio_H_repeat2")

HIGH_PHQ8_THRESHOLD = 15


# =========================
# Metrics
# =========================

def rmse(y_true, y_pred):
    return math.sqrt(mean_squared_error(y_true, y_pred))


# =========================
# Load predictions
# =========================

def load_prediction_level_methods() -> pd.DataFrame:
    fusion_df = pd.read_csv(FUSION_PRED_PATH, dtype={"participant_id": str})

    fusion_df = fusion_df[
        ["participant_id", "fold", "phq8_true", "method", "prediction"]
    ].copy()

    keep_methods = [
        "text_only",
        "audio_only",
        "simple_average",
        "weighted_average_nested",
        "linear_regression",
        "ridge_regression",
    ]

    fusion_df = fusion_df[fusion_df["method"].isin(keep_methods)].copy()

    method_names = {
        "text_only": "Text only / Longformer F",
        "audio_only": "Audio only / Audio H",
        "simple_average": "Simple average fusion",
        "weighted_average_nested": "Weighted average fusion",
        "linear_regression": "Linear regression fusion",
        "ridge_regression": "Ridge regression fusion",
    }

    fusion_df["method"] = fusion_df["method"].map(method_names)

    return fusion_df


def load_feature_level_fusion() -> pd.DataFrame | None:
    if not FEATURE_FUSION_PRED_PATH.exists():
        print(f"[WARN] Feature-level prediction file not found: {FEATURE_FUSION_PRED_PATH}")
        return None

    feature_df = pd.read_csv(FEATURE_FUSION_PRED_PATH, dtype={"participant_id": str})

    # Κρατάμε μόνο την πραγματική πολυτροπική feature-level fusion μέθοδο.
    feature_df = feature_df[
        feature_df["method"] == "audio_text_feature_fusion_v2_nested"
    ].copy()

    if len(feature_df) == 0:
        print("[WARN] No rows found for method: audio_text_feature_fusion_v2_nested")
        return None

    feature_df["method"] = "Feature-level fusion"

    feature_df = feature_df[
        ["participant_id", "fold", "phq8_true", "method", "prediction"]
    ].copy()

    return feature_df


def load_joint_early_fusion() -> pd.DataFrame | None:
    if not JOINT_PRED_PATH.exists():
        print(f"[WARN] Joint prediction file not found: {JOINT_PRED_PATH}")
        return None

    joint_df = pd.read_csv(JOINT_PRED_PATH, dtype={"participant_id": str})

    joint_df = joint_df.rename(
        columns={
            "phq8_pred_joint": "prediction",
        }
    )

    joint_df["method"] = "Joint early fusion"

    joint_df = joint_df[
        ["participant_id", "fold", "phq8_true", "method", "prediction"]
    ].copy()

    return joint_df


def load_predictions() -> pd.DataFrame:
    all_dfs = []

    prediction_level_df = load_prediction_level_methods()
    all_dfs.append(prediction_level_df)

    feature_df = load_feature_level_fusion()
    if feature_df is not None:
        all_dfs.append(feature_df)

    joint_df = load_joint_early_fusion()
    if joint_df is not None:
        all_dfs.append(joint_df)

    df = pd.concat(all_dfs, ignore_index=True)

    df["phq8_true"] = df["phq8_true"].astype(float)
    df["prediction"] = df["prediction"].astype(float)
    df["fold"] = df["fold"].astype(int)

    df = df.sort_values(["method", "fold", "participant_id"]).reset_index(drop=True)

    return df


# =========================
# Tables
# =========================

def make_overall_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for method, g in df.groupby("method"):
        y_true = g["phq8_true"].values
        y_pred = g["prediction"].values

        rows.append(
            {
                "method": method,
                "n": len(g),
                "mae": mean_absolute_error(y_true, y_pred),
                "rmse": rmse(y_true, y_pred),
                "r2": r2_score(y_true, y_pred),
            }
        )

    return pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)


def make_metrics_by_fold_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Υπολογίζει mean/std των metrics ανά fold,
    ώστε να είναι συγκρίσιμο με τους πίνακες του Κεφαλαίου 6.
    """

    fold_rows = []

    for method, method_df in df.groupby("method"):
        for fold, g in method_df.groupby("fold"):
            y_true = g["phq8_true"].values
            y_pred = g["prediction"].values

            fold_rows.append(
                {
                    "method": method,
                    "fold": int(fold),
                    "mae": mean_absolute_error(y_true, y_pred),
                    "rmse": rmse(y_true, y_pred),
                    "r2": r2_score(y_true, y_pred),
                }
            )

    fold_df = pd.DataFrame(fold_rows)

    summary_rows = []

    for method, g in fold_df.groupby("method"):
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


def make_prediction_range_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for method, g in df.groupby("method"):
        true_min = g["phq8_true"].min()
        true_max = g["phq8_true"].max()
        pred_min = g["prediction"].min()
        pred_max = g["prediction"].max()

        rows.append(
            {
                "method": method,
                "n": len(g),
                "true_min": true_min,
                "true_max": true_max,
                "true_mean": g["phq8_true"].mean(),
                "true_std": g["phq8_true"].std(),
                "pred_min": pred_min,
                "pred_max": pred_max,
                "pred_mean": g["prediction"].mean(),
                "pred_std": g["prediction"].std(),
                "true_range": true_max - true_min,
                "pred_range": pred_max - pred_min,
            }
        )

    return pd.DataFrame(rows).sort_values("method").reset_index(drop=True)


def make_high_phq8_summary(df: pd.DataFrame, threshold: int) -> pd.DataFrame:
    rows = []

    for method, g in df.groupby("method"):
        high = g[g["phq8_true"] >= threshold].copy()

        overall_mae = mean_absolute_error(
            g["phq8_true"].values,
            g["prediction"].values,
        )

        if len(high) > 0:
            high_mae = mean_absolute_error(
                high["phq8_true"].values,
                high["prediction"].values,
            )

            high_true_mean = high["phq8_true"].mean()
            high_pred_mean = high["prediction"].mean()

            # Θετική τιμή σημαίνει υποεκτίμηση:
            # πραγματική PHQ-8 τιμή - προβλεπόμενη τιμή
            mean_underestimation = (
                high["phq8_true"] - high["prediction"]
            ).mean()

            pred_min_high = high["prediction"].min()
            pred_max_high = high["prediction"].max()
        else:
            high_mae = np.nan
            high_true_mean = np.nan
            high_pred_mean = np.nan
            mean_underestimation = np.nan
            pred_min_high = np.nan
            pred_max_high = np.nan

        rows.append(
            {
                "method": method,
                "n_total": len(g),
                "n_high_phq8": len(high),
                "overall_mae": overall_mae,
                "high_phq8_mae": high_mae,
                "high_phq8_true_mean": high_true_mean,
                "high_phq8_pred_mean": high_pred_mean,
                "mean_underestimation_high": mean_underestimation,
                "pred_min_high": pred_min_high,
                "pred_max_high": pred_max_high,
            }
        )

    return pd.DataFrame(rows).sort_values("overall_mae").reset_index(drop=True)


def make_scatter_export(df: pd.DataFrame) -> pd.DataFrame:
    """
    Export για πιθανό scatter plot στο Excel.
    Κρατάμε όλες τις τελικές προσεγγίσεις, ώστε να μπορείς να φιλτράρεις.
    """

    return df[
        ["participant_id", "fold", "method", "phq8_true", "prediction"]
    ].sort_values(["method", "fold", "participant_id"])


# =========================
# Main
# =========================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_predictions()

    print("\n=== Loaded predictions ===")
    print(f"Rows: {len(df)}")
    print("\nParticipants per method:")
    print(df.groupby("method")["participant_id"].nunique())

    overall_metrics = make_overall_metrics(df)
    metrics_by_fold_summary = make_metrics_by_fold_summary(df)
    range_summary = make_prediction_range_summary(df)
    high_summary = make_high_phq8_summary(df, HIGH_PHQ8_THRESHOLD)
    scatter_export = make_scatter_export(df)

    overall_metrics_path = OUT_DIR / "overall_metrics_from_predictions.csv"
    metrics_by_fold_path = OUT_DIR / "final_methods_metrics_by_fold_summary.csv"
    range_summary_path = OUT_DIR / "phq8_prediction_range_summary.csv"
    high_summary_path = OUT_DIR / "phq8_high_score_summary.csv"
    scatter_path = OUT_DIR / "phq8_scatter_plot_data.csv"

    overall_metrics.to_csv(overall_metrics_path, index=False)
    metrics_by_fold_summary.to_csv(metrics_by_fold_path, index=False)
    range_summary.to_csv(range_summary_path, index=False)
    high_summary.to_csv(high_summary_path, index=False)
    scatter_export.to_csv(scatter_path, index=False)

    print("\n=== OVERALL METRICS FROM ALL OOF PREDICTIONS ===")
    print(overall_metrics.round(4))

    print("\n=== FINAL METHODS METRICS BY FOLD SUMMARY ===")
    print(metrics_by_fold_summary.round(4))

    print("\n=== PHQ-8 PREDICTION RANGE SUMMARY ===")
    print(range_summary.round(4))

    print(f"\n=== HIGH PHQ-8 SUMMARY | threshold >= {HIGH_PHQ8_THRESHOLD} ===")
    print(high_summary.round(4))

    print("\n[OK] Saved outputs:")
    print(overall_metrics_path)
    print(metrics_by_fold_path)
    print(range_summary_path)
    print(high_summary_path)
    print(scatter_path)


if __name__ == "__main__":
    main()