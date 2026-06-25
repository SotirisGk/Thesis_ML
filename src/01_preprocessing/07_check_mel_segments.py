from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def main():
    index_path = Path("data/processed/mel_segments_index.csv")
    df = pd.read_csv(index_path)

    bad_rows = []
    rows = []

    for _, r in df.iterrows():
        seg_id = r["segment_id"]
        seg_path = Path(r["segment_path"])

        arr = np.load(seg_path)

        rows.append({
            "segment_id": seg_id,
            "shape_0": arr.shape[0],
            "shape_1": arr.shape[1],
        })

        if arr.ndim != 2 or arr.shape != (64, 256):
            bad_rows.append({
                "segment_id": seg_id,
                "segment_path": str(seg_path),
                "shape": arr.shape,
            })

    check_df = pd.DataFrame(rows)

    print("=== MEL SEGMENTS CHECK ===")
    print(f"Total indexed segments: {len(df)}")
    print(f"Checked segments: {len(check_df)}")

    print("\n=== shape_0 summary ===")
    print(check_df["shape_0"].describe())

    print("\n=== shape_1 summary ===")
    print(check_df["shape_1"].describe())

    print("\n=== Unique shapes ===")
    print(check_df.groupby(["shape_0", "shape_1"]).size())

    print(f"\nBad segments: {len(bad_rows)}")

    out_path = Path("data/processed/mel_segments_shapes.csv")
    check_df.to_csv(out_path, index=False)
    print(f"[OK] Wrote {out_path}")

    if bad_rows:
        bad_out = Path("data/processed/mel_segments_bad.csv")
        pd.DataFrame(bad_rows).to_csv(bad_out, index=False)
        print(f"[WARN] Wrote bad segment report: {bad_out}")


if __name__ == "__main__":
    main()