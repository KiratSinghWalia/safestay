
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from detect.data import LABELS, load_split

FEATURES = ["n_chars", "n_words"]


def add_length_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add n_chars and n_words, measured on the raw message text (no prefix)."""
    out = df.copy()
    out["n_chars"] = out["text"].str.len()
    out["n_words"] = out["text"].str.split().str.len()
    return out


def length_table(df: pd.DataFrame) -> pd.DataFrame:
    """25th percentile / median / 75th percentile of n_chars per label."""
    q = df.groupby("primary_label")["n_chars"].quantile([0.25, 0.5, 0.75]).unstack()
    q.columns = ["p25", "median", "p75"]
    q["median_words"] = df.groupby("primary_label")["n_words"].median()
    return q.reindex(LABELS).round(0)


def fit_and_score(model, train: pd.DataFrame, val: pd.DataFrame, name: str) -> float:
    """Train on train, predict val, print per-class scores, return macro-F1."""
    model.fit(train[FEATURES], train["primary_label"])
    pred = model.predict(val[FEATURES])
    macro = f1_score(val["primary_label"], pred, labels=LABELS, average="macro", zero_division=0)
    print(f"=== {name}: macro-F1 on val = {macro:.3f} ===")
    print(classification_report(val["primary_label"], pred, labels=LABELS, digits=3, zero_division=0))
    return macro


def main() -> None:
    train = add_length_features(load_split("train"))
    val = add_length_features(load_split("val"))
    for name, df in (("train", train), ("val", val)):
        print(f"--- {name}: message length (characters) by label ---")
        print(length_table(df).to_string())
        print()

    # Floor 1: always guess the most common label (legit). Uses no information at all.
    fit_and_score(DummyClassifier(strategy="most_frequent"), train, val, "majority class")
    # Floor 2: logistic regression that only sees n_chars and n_words.
    # StandardScaler puts both features on the same scale so the model trains cleanly.
    # class_weight="balanced" stops it from just predicting legit (48% of train).
    length_model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    fit_and_score(length_model, train, val, "length-only logistic regression")


if __name__ == "__main__":
    main()