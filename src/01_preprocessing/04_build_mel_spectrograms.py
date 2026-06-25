from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm


SAMPLE_RATE = 16000
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 512


def main():

    audio_inventory = Path("data/processed/audio_inventory.csv")
    out_dir = Path("data/processed/mels")

    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(audio_inventory)

    print(f"[INFO] audio files: {len(df)}")

    for _, row in tqdm(df.iterrows(), total=len(df)):

        pid = row["participant_id"]
        audio_path = row["audio_path"]

        y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)

        mel = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS
        )

        log_mel = librosa.power_to_db(mel, ref=np.max)

        out_path = out_dir / f"{pid}.npy"

        np.save(out_path, log_mel)

    print(f"[OK] Saved spectrograms to {out_dir}")


if __name__ == "__main__":
    main()