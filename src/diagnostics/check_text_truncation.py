from __future__ import annotations

from pathlib import Path
import pandas as pd

from transformers import AutoTokenizer


MODEL_NAME = "bert-base-uncased"
DATA_PATH = Path("data/processed/dataset_text_labeled.csv")
MAX_LENGTH = 512


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH, dtype={"participant_id": str})

    required_cols = {"participant_id", "split", "text"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    token_lengths = []
    truncated_flags = []

    for _, row in df.iterrows():
        text = str(row["text"]) if pd.notna(row["text"]) else ""

        # Count tokens without truncation
        enc = tokenizer(
            text,
            truncation=False,
            padding=False,
            add_special_tokens=True,
        )

        n_tokens = len(enc["input_ids"])
        token_lengths.append(n_tokens)
        truncated_flags.append(n_tokens > MAX_LENGTH)

    df["n_tokens"] = token_lengths
    df["is_truncated_512"] = truncated_flags

    print("=== OVERALL TOKEN STATS ===")
    print(f"Total samples: {len(df)}")
    print(f"Mean tokens: {df['n_tokens'].mean():.2f}")
    print(f"Median tokens: {df['n_tokens'].median():.2f}")
    print(f"Max tokens: {df['n_tokens'].max()}")
    print(f"Min tokens: {df['n_tokens'].min()}")
    print(f"Samples > {MAX_LENGTH} tokens: {df['is_truncated_512'].sum()} / {len(df)}")
    print(f"Percent truncated: {100 * df['is_truncated_512'].mean():.2f}%")

    print("\n=== BY SPLIT ===")
    for split_name in ["train", "dev", "test"]:
        sub = df[df["split"] == split_name].copy()
        if sub.empty:
            continue

        print(f"\nSplit: {split_name}")
        print(f"  Samples: {len(sub)}")
        print(f"  Mean tokens: {sub['n_tokens'].mean():.2f}")
        print(f"  Median tokens: {sub['n_tokens'].median():.2f}")
        print(f"  Max tokens: {sub['n_tokens'].max()}")
        print(f"  Truncated > {MAX_LENGTH}: {sub['is_truncated_512'].sum()} / {len(sub)}")
        print(f"  Percent truncated: {100 * sub['is_truncated_512'].mean():.2f}%")

    print("\n=== TOP 10 LONGEST TRANSCRIPTS ===")
    cols_to_show = ["participant_id", "split", "n_tokens", "is_truncated_512"]
    print(df.sort_values("n_tokens", ascending=False)[cols_to_show].head(10).to_string(index=False))


if __name__ == "__main__":
    main()