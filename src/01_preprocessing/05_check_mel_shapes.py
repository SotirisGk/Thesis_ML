from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def main():
    mels_dir = Path("data/processed/mels")
    paths = sorted(mels_dir.glob("*.npy"))

    rows = []

    for path in paths:
        arr = np.load(path)
        pid = path.stem

        rows.append({
            "participant_id": pid,
            "n_mels": arr.shape[0],
            "n_frames": arr.shape[1],
        })

    df = pd.DataFrame(rows)

    print("=== MEL SHAPES CHECK ===")
    print(f"Total spectrogram files: {len(df)}")

    print("\n=== n_mels ===")
    print(df["n_mels"].describe())

    print("\n=== n_frames ===")
    print(df["n_frames"].describe())

    print("\n=== Unique n_mels values ===")
    print(sorted(df["n_mels"].unique().tolist()))

    print("\n=== Example rows ===")
    print(df.head())

    out_path = Path("data/processed/mel_shapes.csv")
    df.to_csv(out_path, index=False)
    print(f"\n[OK] Wrote {out_path}")


if __name__ == "__main__":
    main()