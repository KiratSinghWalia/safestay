
import pandas as pd

from detect.data import load_minimal_pairs, load_split


def build_input_text(row) -> str:
    return f"[{row['sender_role']}][{row['booking_status']}] {row['text']}"

def add_input_text(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with an 'input_text' column built row by row."""
    out = df.copy()
    out["input_text"] = out.apply(build_input_text, axis=1)
    return out


def main() -> None:
    train = add_input_text(load_split("train"))
    print("--- 3 train examples ---")
    for text in train["input_text"].head(3):
        print(text)
    pairs = add_input_text(load_minimal_pairs()).sort_values(["pair_id", "primary_label"])
    print("\n--- minimal pairs ---")
    for _, r in pairs.iterrows():
        print(f"{r['pair_id']} {r['primary_label']:20} {r['input_text']}")
    same = pairs.groupby("pair_id")["input_text"].nunique().eq(1)
    print(f"\npairs where the model input is IDENTICAL: {list(same[same].index)}")


if __name__ == "__main__":
    main()