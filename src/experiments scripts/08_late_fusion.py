from __future__ import annotations

from pathlib import Path
import math
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


TEXT_PATH = Path("models/text_model/text_run_longformer_F/dev_predictions_participant.csv")
AUDIO_PATH = Path("models/audio_run_A/dev_predictions_participant.csv")
OUT_DIR = Path("runs/fusion")


def regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2


def evaluate_and_print(name: str, df: pd.DataFrame, pred_col: str):
    mae, rmse, r2 = regression_metrics(df["phq8_true"], df[pred_col])

    print(f"\n=== {name} ===")
    print(f"MAE : {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2  : {r2:.4f}")

    return {
        "fusion_name": name,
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

    results = []

    results.append(evaluate_and_print("Text only", merged, "phq8_pred_text"))
    results.append(evaluate_and_print("Audio only", merged, "phq8_pred_audio"))

    fusion_setups = [
        ("Fusion avg", 0.5, 0.5),
        ("Fusion text=0.4, audio=0.6", 0.4, 0.6),
        ("Fusion text=0.3, audio=0.7", 0.3, 0.7),
        ("Fusion text=0.2, audio=0.8", 0.2, 0.8),
    ]

    for name, w_text, w_audio in fusion_setups:
        col_name = f"phq8_fusion_text_{w_text:.1f}_audio_{w_audio:.1f}"

        merged[col_name] = (
            w_text * merged["phq8_pred_text"] +
            w_audio * merged["phq8_pred_audio"]
        )

        results.append(evaluate_and_print(name, merged, col_name))

    merged_out = OUT_DIR / "fusion_predictions.csv"
    results_out = OUT_DIR / "fusion_results.csv"

    merged.to_csv(merged_out, index=False)
    pd.DataFrame(results).to_csv(results_out, index=False)

    print(f"\n[OK] Saved merged predictions to: {merged_out}")
    print(f"[OK] Saved fusion results to: {results_out}")


if __name__ == "__main__":
    main()