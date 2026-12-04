
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.pipeline import FeatureUnion, make_pipeline
from detect.data import LABELS, load_split
from detect.inputs import add_input_text
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
LENGTH_FLOOR = 0.510  # macro-F1 of the length-only model on val (Lesson 2.2)


def build_vectorizer():
       # word (0.782): TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2)
    # word+char (0.807): FeatureUnion of word + char
    return TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), min_df=2)

def build_model():
    return make_pipeline(build_vectorizer(), LogisticRegression(class_weight="balanced", max_iter=2000))


def top_features(model, k: int = 8) -> None:
    """Print the k features with the largest positive weight for each label."""
    vec, clf = model[0], model[-1]
    names = np.array(vec.get_feature_names_out())
    for label, weights in zip(clf.classes_, clf.coef_):
        top = names[np.argsort(weights)[::-1][:k]]
        print(f"{label:22} " + " | ".join(repr(t) for t in top))


def show_errors(val: pd.DataFrame, pred, true_label: str, pred_label: str) -> None:
    """Print the val messages with this true label that the model predicted as pred_label."""
    mask = (val["primary_label"] == true_label) & (pred == pred_label)
    rows = val[mask]
    print(f"\n--- true {true_label} -> predicted {pred_label}: {len(rows)} messages ---")
    for _, r in rows.iterrows():
        tags = [r.get("language", "?")]
        if r.get("hard_negative") is True:
            tags.append("HARD_NEG")
        if r.get("obfuscated") is True:
            tags.append(f"OBF:{r.get('obfuscation_style')}")
        print(f"[{','.join(map(str, tags))}] {r['input_text']}")

def main() -> None:
    train = add_input_text(load_split("train"))
    val = add_input_text(load_split("val"))
    model = build_model()
    model.fit(train["input_text"], train["primary_label"])
    pred = model.predict(val["input_text"])
    macro = f1_score(val["primary_label"], pred, labels=LABELS, average="macro", zero_division=0)
    print(f"=== TF-IDF + LR: macro-F1 on val = {macro:.3f}  (length floor = {LENGTH_FLOOR}) ===")
    print(classification_report(val["primary_label"], pred, labels=LABELS, digits=3, zero_division=0))
    short = ["legit", "contact", "payment", "phishing"]
    cm = confusion_matrix(val["primary_label"], pred, labels=LABELS)
    print("--- confusion matrix (rows = true label, columns = predicted) ---")
    print(pd.DataFrame(cm, index=[f"true {s}" for s in short], columns=[f"pred {s}" for s in short]).to_string())
    show_errors(val, pred, "legit", "off_platform_payment")    # innocent users flagged
    show_errors(val, pred, "off_platform_payment", "legit")    # scams let through
    print(f"\nvocabulary size: {len(model[0].get_feature_names_out())}\n")


if __name__ == "__main__":
    main()