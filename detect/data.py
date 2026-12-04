"""
loading data to a dataframe.
"""
from pathlib import Path

import pandas as pd

DATA_DIR = Path("data/final")
PAIRS_PATH = Path("data/minimal_pairs.jsonl")
SPLITS = ("train", "val", "test")
LABELS = ["legit", "contact_sharing", "off_platform_payment", "phishing_link"]

# Columns every model step needs. If one is missing, fail loudly now, not later.
CONTEXT_COLS = ["sender_role", "booking_status", "language", "text", "primary_label"]
SPLIT_REQUIRED = ["message_id", *CONTEXT_COLS]
PAIR_REQUIRED = ["pair_id", "edit", *CONTEXT_COLS]


def _read_jsonl(path: Path, required: list[str]) -> pd.DataFrame:
    # lines=True: one JSON object per line. dtype=False / convert_dates=False:
    # keep values exactly as written (no guessing types, no date parsing).
    df = pd.read_json(path, lines=True, dtype=False)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    bad = set(df["primary_label"]) - set(LABELS)
    if bad:
        raise ValueError(f"{path}: unknown labels {bad}")
    return df


def load_split(name: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load one split: 'train', 'val' or 'test'."""
    if name not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {name!r}")
    return _read_jsonl(Path(data_dir) / f"{name}.jsonl", SPLIT_REQUIRED)


def load_splits(data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    """Load all three splits into a dict: {'train': df, 'val': df, 'test': df}."""
    return {name: load_split(name, data_dir) for name in SPLITS}


def load_minimal_pairs(path: Path = PAIRS_PATH) -> pd.DataFrame:
    """Load the hand-written minimal pairs (rows sharing a pair_id are one pair)."""
    return _read_jsonl(Path(path), PAIR_REQUIRED)


def main() -> None:
    splits = load_splits()
    for name, df in splits.items():
        counts = df["primary_label"].value_counts().reindex(LABELS, fill_value=0)
        hinglish = (df["language"] == "hinglish").mean()
        print(f"{name:5} rows={len(df):4}  " + "  ".join(f"{k}={v}" for k, v in counts.items())
              + f"  hinglish={hinglish:.0%}")
    pairs = load_minimal_pairs()
    print(f"minimal pairs: {len(pairs)} rows, {pairs['pair_id'].nunique()} pair_ids")
    


if __name__ == "__main__":
    main()