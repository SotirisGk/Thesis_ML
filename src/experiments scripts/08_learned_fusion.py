from __future__ import annotations

from pathlib import Path
import math
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


TEXT_PATH = Path("models/text_model/text_run_longformer_F/dev_predictions_participant.csv")
AUDIO_PATH = Path("models/audio_run_A/dev_predictions_participant.csv")
OUT_DIR = Path("runs/fusion_learned")


def regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2


def print_metrics(name: str, y_true, y_pred):
    mae, rmse, r2 = regression_metrics(y_true, y_pred)

    print(f"\n=== {name} ===")
    print(f"MAE : {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2  : {r2:.4f}")

    return {
        "model": name,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    text_df = pd.read_csv(TEXT_PATH, dtype={"participant_id": str})
    audio_df = pd.read_csv(AUDIO_PATH, dtype={"participant_id": str})

    text_df = text_df[["participant_id", "phq8_true", "phq8_pred_text"]].copy()
    audio_df = audio_df.rename(
        columns={"y_pred": "phq8_pred_audio"}
    )[["participant_id", "phq8_pred_audio"]].copy()

    merged = pd.merge(text_df, audio_df, on="participant_id", how="inner")

    if len(merged) == 0:
        raise ValueError("Empty merge result. Check participant_id alignment.")

    X = merged[["phq8_pred_text", "phq8_pred_audio"]].values
    y = merged["phq8_true"].values

    results = []

    results.append(print_metrics("Text only", y, merged["phq8_pred_text"]))
    results.append(print_metrics("Audio only", y, merged["phq8_pred_audio"]))

    # Linear Regression meta-model
    lin_model = LinearRegression()
    lin_model.fit(X, y)
    merged["phq8_pred_fusion_linear"] = lin_model.predict(X)

    print("\n[Linear Regression coefficients]")
    print(f"Intercept: {lin_model.intercept_:.6f}")
    print(f"Weight text : {lin_model.coef_[0]:.6f}")
    print(f"Weight audio: {lin_model.coef_[1]:.6f}")

    results.append(
        print_metrics("Learned Fusion - Linear Regression", y, merged["phq8_pred_fusion_linear"])
    )

    # Ridge Regression meta-model
    ridge_model = Ridge(alpha=1.0)
    ridge_model.fit(X, y)
    merged["phq8_pred_fusion_ridge"] = ridge_model.predict(X)

    print("\n[Ridge Regression coefficients]")
    print(f"Intercept: {ridge_model.intercept_:.6f}")
    print(f"Weight text : {ridge_model.coef_[0]:.6f}")
    print(f"Weight audio: {ridge_model.coef_[1]:.6f}")

    results.append(
        print_metrics("Learned Fusion - Ridge Regression", y, merged["phq8_pred_fusion_ridge"])
    )

    merged_out = OUT_DIR / "fusion_learned_predictions.csv"
    results_out = OUT_DIR / "fusion_learned_results.csv"

    merged.to_csv(merged_out, index=False)
    pd.DataFrame(results).to_csv(results_out, index=False)

    print(f"\n[OK] Saved learned fusion predictions to: {merged_out}")
    print(f"[OK] Saved learned fusion results to: {results_out}")


if __name__ == "__main__":
    main()