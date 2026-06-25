from __future__ import annotations

import os
from pathlib import Path
import pandas as pd


def main():
    daic_dir = Path(os.environ.get("DAIC_WOZ_DIR", r"D:\datasets\data"))
    labels_path = Path("data/processed/labels.csv")

    labels = pd.read_csv(labels_path)
    participants = labels["participant_id"].astype(str).tolist()

    missing_audio = []
    found_audio = []

    for pid in participants:
        audio1 = daic_dir / f"{pid}_P" / f"{pid}_AUDIO.wav"
        audio2 = daic_dir / f"{pid}_P" / f"{pid}.wav"

        if audio1.exists():
            found_audio.append((pid, str(audio1)))
        elif audio2.exists():
            found_audio.append((pid, str(audio2)))
        else:
            missing_audio.append(pid)

    print("=== AUDIO CHECK ===")
    print(f"Participants in labels: {len(participants)}")
    print(f"Audio files found: {len(found_audio)}")
    print(f"Missing audio: {len(missing_audio)}")

    if missing_audio:
        print("\nMissing audio participants:")
        print(missing_audio[:20])

    out_path = Path("data/processed/audio_inventory.csv")
    pd.DataFrame(found_audio, columns=["participant_id", "audio_path"]).to_csv(out_path, index=False)

    print(f"\n[OK] Wrote {out_path}")


if __name__ == "__main__":
    main()