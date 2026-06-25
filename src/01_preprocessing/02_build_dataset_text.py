from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Tuple, List

import pandas as pd


def clean_text(s: str) -> str:
    s = str(s).strip().lower()
    s = s.replace("scrubbed_entry", " ")
    s = re.sub(r"<[^>]+>", " ", s)       # <laugh> etc
    s = re.sub(r"\[[^\]]+\]", " ", s)    # [noise] etc
    s = re.sub(r"\s+", " ", s).strip()
    return s


def read_transcript(path: Path) -> pd.DataFrame:
    """
    DAIC transcripts may be TSV or CSV depending on source/handling.
    This reader tries TSV first, then CSV, then delimiter inference.
    """
    # 1) Try TSV
    try:
        df = pd.read_csv(path, sep="\t")
        # If it came as one column with comma-separated header, re-read as CSV
        if df.shape[1] == 1 and "," in str(df.columns[0]):
            df = pd.read_csv(path)
    except Exception:
        df = None

    # 2) Try CSV if TSV failed
    if df is None:
        try:
            df = pd.read_csv(path)
            # If it came as one column with tab-joined header, re-read as TSV
            if df.shape[1] == 1 and "\t" in str(df.columns[0]):
                df = pd.read_csv(path, sep="\t")
        except Exception:
            df = None

    # 3) Final fallback: infer delimiter
    if df is None:
        df = pd.read_csv(path, sep=None, engine="python")
        if df.shape[1] == 1 and "\t" in str(df.columns[0]):
            df = pd.read_csv(path, sep="\t", engine="python")

    # Normalize column names
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def main() -> None:
    daic_dir = Path(os.environ.get("DAIC_WOZ_DIR", r"D:\datasets\data"))
    labels_path = Path("data/processed/labels.csv")
    out_path = Path("data/processed/dataset_text.csv")
    out_labeled_path = Path("data/processed/dataset_text_labeled.csv")
    errors_path = Path("data/processed/dataset_text_read_errors.csv")

    labels = pd.read_csv(labels_path, dtype={"participant_id": str})
    print(f"[INFO] labels rows loaded: {len(labels)}")
    print(f"[INFO] daic_dir: {daic_dir}")

    rows = []
    missing_transcripts = 0
    read_errors: List[Tuple[str, str]] = []
    empty_text = 0

    for _, r in labels.iterrows():
        pid = r["participant_id"]
        split = r["split"]

        transcript_path = daic_dir / f"{pid}_P" / f"{pid}_TRANSCRIPT.csv"
        if not transcript_path.exists():
            missing_transcripts += 1
            continue

        try:
            df = read_transcript(transcript_path)
        except Exception as e:
            read_errors.append((pid, f"read_failed: {e}"))
            continue

        # Validate required columns (case-insensitive already)
        if "speaker" not in df.columns or "value" not in df.columns:
            read_errors.append((pid, f"bad_schema: columns={list(df.columns)}"))
            continue

        speaker = df["speaker"].astype(str).str.strip().str.lower()
        # robust match
        part = df.loc[speaker.str.startswith("participant"), "value"].dropna().astype(str)

        part_clean = part.map(clean_text)
        part_clean = part_clean[part_clean.str.len() > 0]

        text = " ".join(part_clean.tolist())
        n_utts = int(part_clean.shape[0])
        n_words = int(len(text.split())) if text else 0
        if n_words == 0:
            empty_text += 1

        rows.append(
            {
                "participant_id": pid,
                "split": split,
                "text": text,
                "n_utts": n_utts,
                "n_words": n_words,
                "phq8": r.get("phq8"),
                "y": r.get("y"),
            }
        )

    out = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    labeled = out[out["split"].isin(["train", "dev"])].copy()
    labeled.to_csv(out_labeled_path, index=False)

    if read_errors:
        pd.DataFrame(read_errors, columns=["participant_id", "error"]).to_csv(errors_path, index=False)

    print(f"[OK] Wrote {out_path} with {len(out)} rows")
    print(f"[OK] Wrote {out_labeled_path} with {len(labeled)} labeled rows (train+dev)")
    print(f"[INFO] missing_transcripts: {missing_transcripts}")
    print(f"[INFO] read_errors: {len(read_errors)} (see {errors_path} if >0)")
    print(f"[INFO] empty_text_rows: {empty_text}")


if __name__ == "__main__":
    main()