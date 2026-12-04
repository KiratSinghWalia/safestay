
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from detect.data import LABELS, load_minimal_pairs, load_split
from detect.embed import embed_frame
from detect.evaluate import print_confusion

TFIDF_VAL_MACRO_F1 = 0.831  # chosen char TF-IDF model on val (Lesson 2.3)

# YOUR CHOICE: "none" = embedding only, "onehot" = embedding + who sent it + booking stage
CONTEXT = "onehot"
CONTEXT_COLUMNS = [
    ("sender_role", "host"), ("sender_role", "guest"),
    ("booking_status", "inquiry"), ("booking_status", "confirmed"),
    ("booking_status", "cancelled"), ("booking_status", "unknown"),
]


def context_features(df: pd.DataFrame) -> np.ndarray:
    """One 0/1 column per (field, value), always in the same order for every split."""
    return np.column_stack([(df[field] == value).astype(float).to_numpy() for field, value in CONTEXT_COLUMNS])


def build_features(df: pd.DataFrame, name: str) -> np.ndarray:
    emb = embed_frame(df, name)
    if CONTEXT == "none":
        return emb
    return np.hstack([emb, context_features(df)])


def build_classifier():
    # StandardScaler puts embedding numbers and 0/1 context columns on the same scale.
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))


def scam_score(clf, X: np.ndarray) -> np.ndarray:
    """1 - P(legit), same definition as Lesson 2.4."""
    legit_col = list(clf.classes_).index("legit")
    return 1 - clf.predict_proba(X)[:, legit_col]


def pairs_check(clf) -> None:
    """Same rule as Lesson 2.5: a minimal pair passes only if BOTH sides are labelled right."""
    pairs = load_minimal_pairs()
    X = build_features(pairs, "pairs")
    pairs = pairs.assign(pred=clf.predict(X), score=scam_score(clf, X))
    passed = 0
    for pair_id, part in pairs.groupby("pair_id"):
        ok = bool((part["pred"] == part["primary_label"]).all())
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'} {pair_id} (edit: {part['edit'].iloc[0]})")
        for _, r in part.iterrows():
            mark = "ok " if r["pred"] == r["primary_label"] else "XX "
            print(f"   {mark} true={r['primary_label']:20} pred={r['pred']:20} score={r['score']:.2f}  {r['text'][:60]}")
    print(f"\nminimal pairs passed: {passed}/{pairs['pair_id'].nunique()}   (char TF-IDF passed 5/8)")


def main() -> None:
    train, val = load_split("train"), load_split("val")
    X_train, X_val = build_features(train, "train"), build_features(val, "val")
    clf = build_classifier()
    clf.fit(X_train, train["primary_label"])
    pred = clf.predict(X_val)
    macro = f1_score(val["primary_label"], pred, labels=LABELS, average="macro", zero_division=0)
    print(f"=== embeddings + LR (context={CONTEXT}, {X_train.shape[1]} features): "
          f"val macro-F1 = {macro:.3f}   (char TF-IDF = {TFIDF_VAL_MACRO_F1}) ===")
    print(classification_report(val["primary_label"], pred, labels=LABELS, digits=3, zero_division=0))
    print_confusion(val["primary_label"], pred)
    auc = roc_auc_score(val["primary_label"] != "legit", scam_score(clf, X_val))
    print(f"\nROC-AUC scam vs legit = {auc:.3f}   (char TF-IDF = 0.834)")

    print(f"\n--- minimal pairs (context={CONTEXT}) ---")
    pairs_check(clf)


if __name__ == "__main__":
    main()