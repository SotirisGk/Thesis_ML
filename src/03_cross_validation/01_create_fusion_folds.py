from pathlib import Path
import pandas as pd

from sklearn.model_selection import KFold

TEXT_PATH = Path("data/processed/dataset_text.csv")
AUDIO_PATH = Path("data/processed/mel_segments_index.csv")
OUT_PATH = Path("data/processed/fusion_folds.csv")

N_SPLITS = 5
RANDOM_STATE = 42


def main():
    text_df = pd.read_csv(TEXT_PATH, dtype={"participant_id": str})
    audio_df = pd.read_csv(AUDIO_PATH, dtype={"participant_id": str})

    # Keep only labeled train/dev participants
    text_labeled = text_df[
        text_df["split"].isin(["train", "dev"])
    ].dropna(subset=["phq8"]).copy()

    audio_labeled = audio_df[
        audio_df["split"].isin(["train", "dev"])
    ].dropna(subset=["phq8"]).copy()

    # One row per participant
    text_participants = (
        text_labeled.groupby("participant_id", as_index=False)
        .agg(phq8_text=("phq8", "first"))
    )

    audio_participants = (
        audio_labeled.groupby("participant_id", as_index=False)
        .agg(phq8_audio=("phq8", "first"))
    )

    # Keep only participants that have both text and audio
    participants = text_participants.merge(
        audio_participants,
        on="participant_id",
        how="inner"
    )

    # Check label consistency between modalities
    mismatched = participants[
        participants["phq8_text"] != participants["phq8_audio"]
    ]

    if len(mismatched) > 0:
        print("[WARNING] Found PHQ8 mismatches between text and audio:")
        print(mismatched.head(20))
        raise ValueError("PHQ8 labels do not match between text and audio.")

    participants = participants.rename(columns={"phq8_text": "phq8"})
    participants = participants[["participant_id", "phq8"]].copy()

    participants = participants.sort_values("participant_id").reset_index(drop=True)

    print("=== Participants used for fusion folds ===")
    print(f"Text labeled participants: {text_participants['participant_id'].nunique()}")
    print(f"Audio labeled participants: {audio_participants['participant_id'].nunique()}")
    print(f"Common labeled participants: {len(participants)}")

    if len(participants) < N_SPLITS:
        raise ValueError(
            f"Not enough participants ({len(participants)}) for {N_SPLITS}-fold CV."
        )

    # Create folds at participant level
    kf = KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    participants["fold"] = -1

    for fold_idx, (_, val_idx) in enumerate(kf.split(participants)):
        participants.loc[val_idx, "fold"] = fold_idx

    print("\n=== Fold counts ===")
    print(participants["fold"].value_counts().sort_index())

    print("\n=== PHQ8 summary by fold ===")
    print(
        participants.groupby("fold")["phq8"]
        .agg(["count", "mean", "std", "min", "max"])
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    participants.to_csv(OUT_PATH, index=False)

    print(f"\n[OK] Wrote fusion folds to: {OUT_PATH}")
    print("\nHead:")
    print(participants.head())


if __name__ == "__main__":
    main()