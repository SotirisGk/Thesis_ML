
from __future__ import annotations

import os
import glob
import pandas as pd

PHQ8_THRESHOLD = 10


def _find_split_file(base_dir: str, keyword: str) -> str:
    """
    Find a split CSV under base_dir matching keyword (train/dev/test).
    DAIC-WOZ layouts can vary a bit, so we search broadly.
    """
    patterns = [
        os.path.join(base_dir, f"*{keyword}*Depression*AVEC*.csv"),
        os.path.join(base_dir, f"*{keyword}*split*Depression*AVEC*.csv"),
        os.path.join(base_dir, f"*{keyword}*AVEC*.csv"),
        os.path.join(base_dir, f"*{keyword}*.csv"),
        os.path.join(base_dir, "**", f"*{keyword}*Depression*AVEC*.csv"),
        os.path.join(base_dir, "**", f"*{keyword}*split*Depression*AVEC*.csv"),
        os.path.join(base_dir, "**", f"*{keyword}*AVEC*.csv"),
        os.path.join(base_dir, "**", f"*{keyword}*.csv"),
    ]

    hits: list[str] = []
    for pat in patterns:
        hits.extend(glob.glob(pat, recursive=True))

    # Prefer files that mention both Depression and AVEC (most specific)
    hits = sorted(
        hits,
        key=lambda p: (
            ("Depression" not in os.path.basename(p)),
            ("AVEC" not in os.path.basename(p)),
            len(p),
        ),
    )

    if not hits:
        raise FileNotFoundError(
            f"Could not find a '{keyword}' split CSV under: {base_dir}\n"
            f"Tried patterns:\n- " + "\n- ".join(patterns)
        )

    return hits[0]


def _load_split(path: str, split_name: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Normalize participant id column
    col_pid = None
    for c in ["Participant_ID", "participant_ID", "Participant", "subject_id", "ID"]:
        if c in df.columns:
            col_pid = c
            break
    if col_pid is None:
        raise ValueError(
            f"Can't find participant id column in {path}. Columns: {list(df.columns)}"
        )

    # Normalize PHQ-8 column (if present)
    col_phq = None
    for c in ["PHQ8_Score", "phq8", "PHQ8", "phq_score"]:
        if c in df.columns:
            col_phq = c
            break

    out = pd.DataFrame(
        {
            "participant_id": pd.to_numeric(df[col_pid], errors="coerce").astype("Int64"),
            "split": split_name,
        }
    )

    if col_phq is not None:
        out["phq8"] = pd.to_numeric(df[col_phq], errors="coerce")
    else:
        out["phq8"] = pd.NA

    # If dataset already contains a binary label column, use it; else compute from phq8
    col_y = None
    for c in ["depressed", "Depressed", "PHQ8_Binary", "label", "Label"]:
        if c in df.columns:
            col_y = c
            break

    if col_y is not None:
        out["y"] = pd.to_numeric(df[col_y], errors="coerce").astype("Int64")
    else:
    # Αν δεν υπάρχει PHQ8, δεν μπορούμε να ορίσουμε y 
    # π.χ. test split χωρίς labels
        if out["phq8"].isna().all():
            print(f"[WARN] No PHQ8/label in {path}. Will keep y as NA for split={split_name}.")
            out["y"] = pd.NA
        else:
            out["y"] = (out["phq8"] >= PHQ8_THRESHOLD).astype("Int64")


    return out


def main() -> None:
    # Dataset root, where your split CSVs live
    daic_dir = os.environ.get("DAIC_WOZ_DIR", r"D:\datasets\data")

    train_csv = _find_split_file(daic_dir, "train")
    dev_csv = _find_split_file(daic_dir, "dev")
    test_csv = _find_split_file(daic_dir, "test")

    print("[INFO] DAIC_WOZ_DIR =", daic_dir)
    print("[INFO] Using split files:")
    print("  train:", train_csv)
    print("  dev:  ", dev_csv)
    print("  test: ", test_csv)

    df_train = _load_split(train_csv, "train")
    df_dev = _load_split(dev_csv, "dev")
    df_test = _load_split(test_csv, "test")

    labels = pd.concat([df_train, df_dev, df_test], ignore_index=True)

    # Drop duplicates defensively (each participant should appear once)
    labels = labels.drop_duplicates(subset=["participant_id"], keep="first")
    labels = labels.sort_values("participant_id").reset_index(drop=True)

    # Sanity checks
    if labels["participant_id"].isna().any():
        bad = labels[labels["participant_id"].isna()]
        raise ValueError(f"Found missing participant_id rows:\n{bad.head(10)}")

    missing_y = labels[labels["y"].isna()]
    if len(missing_y) > 0:
    # Επιτρέπουμε missing labels μόνο στο test split
        not_test = missing_y[missing_y["split"] != "test"]
        if len(not_test) > 0:
            raise ValueError(f"Found missing labels outside test:\n{not_test.head(10)}")
        
    bad_y = labels.dropna(subset=["y"])
    bad_y = bad_y[~bad_y["y"].isin([0, 1])]
    if len(bad_y) > 0:
        raise ValueError(f"Found non-binary y values:\n{bad_y.head(10)}")

    out_dir = os.path.join("data", "processed")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "labels.csv")
    labels.to_csv(out_path, index=False)

    print(f"[OK] Wrote {out_path} with {len(labels)} participants")
    print(labels.groupby(["split", "y"]).size().rename("count").reset_index())


if __name__ == "__main__":
    main()
