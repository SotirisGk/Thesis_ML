from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


SEGMENT_FRAMES = 256
HOP_FRAMES = 128


def main():
    mels_dir = Path("data/processed/mels")
    labels_path = Path("data/processed/labels.csv")
    out_dir = Path("data/processed/mel_segments")
    out_csv = Path("data/processed/mel_segments_index.csv")

    out_dir.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(labels_path, dtype={"participant_id": str})
    label_map = labels.set_index("participant_id").to_dict(orient="index")

    rows = []
    total_segments = 0
    files_processed = 0
    skipped_too_short = 0

    for mel_path in sorted(mels_dir.glob("*.npy")):
        pid = mel_path.stem
        arr = np.load(mel_path)   # expected shape: [64, T]

        if pid not in label_map:
            continue

        if arr.ndim != 2:
            print(f"[WARN] Skipping {pid}: expected 2D array, got shape={arr.shape}")
            continue

        n_mels, T = arr.shape
        if T < SEGMENT_FRAMES:
            skipped_too_short += 1
            continue

        seg_idx = 0

        for start in range(0, T - SEGMENT_FRAMES + 1, HOP_FRAMES):
            end = start + SEGMENT_FRAMES
            seg = arr[:, start:end]

            seg_name = f"{pid}_seg{seg_idx:04d}.npy"
            seg_path = out_dir / seg_name
            np.save(seg_path, seg)

            meta = label_map[pid]
            rows.append(
                {
                    "segment_id": seg_name.replace(".npy", ""),
                    "participant_id": pid,
                    "split": meta["split"],
                    "phq8": meta["phq8"],
                    "y": meta["y"],
                    "segment_path": str(seg_path),
                    "n_mels": n_mels,
                    "n_frames": seg.shape[1],
                    "start_frame": start,
                    "end_frame": end,
                }
            )

            seg_idx += 1
            total_segments += 1

        files_processed += 1

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    print("=== MEL SEGMENTS BUILD ===")
    print(f"Mel files processed: {files_processed}")
    print(f"Total segments created: {total_segments}")
    print(f"Skipped too short: {skipped_too_short}")
    print(f"[OK] Wrote index: {out_csv}")

    if len(df) > 0:
        print("\n=== Segments by split ===")
        print(df["split"].value_counts(dropna=False))

        print("\n=== Segments per participant (summary) ===")
        seg_counts = df.groupby("participant_id").size()
        print(seg_counts.describe())


if __name__ == "__main__":
    main()