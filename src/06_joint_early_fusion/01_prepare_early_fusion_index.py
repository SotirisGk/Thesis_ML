from __future__ import annotations

from pathlib import Path
import json
import pandas as pd
import numpy as np


# =========================
# Config
# =========================

TEXT_PATH = Path("data/processed/dataset_text.csv")
AUDIO_INDEX_PATH = Path("data/processed/mel_segments_index.csv")
FOLDS_PATH = Path("data/processed/fusion_folds.csv")

OUT_PATH = Path("data/processed/early_fusion_participant_index.csv")
SUMMARY_PATH = Path("data/processed/early_fusion_participant_index_summary.json")


def infer_participant_split(audio_group: pd.DataFrame, text_row: pd.Series | None):
    """
    Prefer text split if available, otherwise audio split.
    """

    if text_row is not None and "split" in text_row.index:
        split_value = text_row.get("split")
        if pd.notna(split_value):
            return str(split_value)

    if "split" in audio_group.columns:
        splits = audio_group["split"].dropna().astype(str).unique().tolist()
        if len(splits) == 1:
            return splits[0]
        if len(splits) > 1:
            # Usually should not happen for one participant
            return "|".join(sorted(splits))

    return "unknown"


def get_text_row(text_df: pd.DataFrame, participant_id: str):
    rows = text_df[text_df["participant_id"].astype(str) == str(participant_id)]
    if len(rows) == 0:
        return None

    if len(rows) > 1:
        print(f"[WARN] Multiple text rows for participant {participant_id}. Keeping first.")

    return rows.iloc[0]


def main():
    print("=== Preparing early fusion participant index ===")
    print(f"TEXT_PATH: {TEXT_PATH}")
    print(f"AUDIO_INDEX_PATH: {AUDIO_INDEX_PATH}")
    print(f"FOLDS_PATH: {FOLDS_PATH}")
    print(f"OUT_PATH: {OUT_PATH}")

    text_df = pd.read_csv(TEXT_PATH, dtype={"participant_id": str})
    audio_df = pd.read_csv(AUDIO_INDEX_PATH, dtype={"participant_id": str})
    folds_df = pd.read_csv(FOLDS_PATH, dtype={"participant_id": str})

    print("\n=== Loaded files ===")
    print(f"Text rows: {len(text_df)} | participants: {text_df['participant_id'].nunique()}")
    print(f"Audio rows/segments: {len(audio_df)} | participants: {audio_df['participant_id'].nunique()}")
    print(f"Fold rows: {len(folds_df)} | participants: {folds_df['participant_id'].nunique()}")

    print("\nAudio split counts:")
    print(audio_df["split"].value_counts(dropna=False))

    if "split" in text_df.columns:
        print("\nText split counts:")
        print(text_df["split"].value_counts(dropna=False))

    # Fold map for labeled train/dev participants
    fold_map = {}
    phq8_fold_map = {}

    for _, row in folds_df.iterrows():
        pid = str(row["participant_id"])
        fold_map[pid] = int(row["fold"])
        phq8_fold_map[pid] = float(row["phq8"])

    all_audio_participants = sorted(audio_df["participant_id"].astype(str).unique().tolist())

    rows = []

    for pid in all_audio_participants:
        audio_group = audio_df[audio_df["participant_id"].astype(str) == pid].copy()

        text_row = get_text_row(text_df, pid)

        if text_row is None:
            print(f"[WARN] Participant {pid} has audio but no text. Skipping.")
            continue

        text_value = text_row.get("text", None)

        if pd.isna(text_value) or str(text_value).strip() == "":
            print(f"[WARN] Participant {pid} has empty text. Skipping.")
            continue

        audio_group = audio_group.sort_values("segment_id").reset_index(drop=True)

        segment_paths = audio_group["segment_path"].astype(str).tolist()

        if len(segment_paths) == 0:
            print(f"[WARN] Participant {pid} has no audio segments. Skipping.")
            continue

        split_value = infer_participant_split(audio_group, text_row)

        # phq8 source:
        # - labeled participants: from folds_df if available
        # - otherwise from text/audio if present
        phq8_value = None

        if pid in phq8_fold_map:
            phq8_value = phq8_fold_map[pid]
        elif "phq8" in text_row.index and pd.notna(text_row.get("phq8")):
            phq8_value = float(text_row.get("phq8"))
        elif "phq8" in audio_group.columns and audio_group["phq8"].notna().any():
            phq8_value = float(audio_group["phq8"].dropna().iloc[0])

        fold_value = fold_map.get(pid, np.nan)

        rows.append(
            {
                "participant_id": pid,
                "split": split_value,
                "fold": fold_value,
                "phq8": phq8_value,
                "text": str(text_value),
                "audio_segment_paths_json": json.dumps(segment_paths, ensure_ascii=False),
                "n_audio_segments": len(segment_paths),
            }
        )

    out_df = pd.DataFrame(rows)

    # Sort: labeled folds first, then test
    out_df["participant_id_int_sort"] = out_df["participant_id"].astype(int)
    out_df = out_df.sort_values(["split", "participant_id_int_sort"]).drop(columns=["participant_id_int_sort"])
    out_df = out_df.reset_index(drop=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_PATH, index=False)

    labeled_df = out_df[out_df["phq8"].notna()].copy()
    test_df = out_df[out_df["split"].astype(str).str.lower().eq("test")].copy()

    summary = {
        "output_path": str(OUT_PATH),
        "n_rows": int(len(out_df)),
        "n_participants": int(out_df["participant_id"].nunique()),
        "n_labeled_participants": int(labeled_df["participant_id"].nunique()),
        "n_test_participants": int(test_df["participant_id"].nunique()),
        "split_counts": out_df["split"].value_counts(dropna=False).to_dict(),
        "fold_counts_labeled": labeled_df["fold"].value_counts(dropna=False).sort_index().to_dict(),
        "audio_segments_min": int(out_df["n_audio_segments"].min()) if len(out_df) else 0,
        "audio_segments_max": int(out_df["n_audio_segments"].max()) if len(out_df) else 0,
        "audio_segments_mean": float(out_df["n_audio_segments"].mean()) if len(out_df) else 0.0,
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("=== EARLY FUSION PARTICIPANT INDEX SUMMARY ===")
    print("=" * 70)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    print(f"\n[OK] Wrote participant index: {OUT_PATH}")
    print(f"[OK] Wrote summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()