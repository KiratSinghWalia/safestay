
import pandas as pd
from sklearn.linear_model import LogisticRegression
import re
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from detect.data import LABELS, load_minimal_pairs, load_split
from detect.data import LABELS, load_split
from detect.inputs import add_input_text
from detect.length_baseline import FEATURES, add_length_features
from detect.policy import NO_BLOCK, policy_cost, scam_scores
from detect.tfidf_baseline import build_model
HELD_OUT_STYLES = {"at_dot", "leet_keyword"}  # disguise styles that appear ONLY in test
# Frozen in Lesson 2.4 on val. Do NOT change these after looking at test.
POLICY_LOW, POLICY_HIGH = 0.30, NO_BLOCK   # Ch4: cheapest never-auto-block cut-off on val (data v2)
SHORT = ["legit", "contact", "payment", "phishing"]
def minimal_pairs_check(model) -> None:
    """Predict both sides of every minimal pair; a pair passes only if BOTH sides are right."""
    pairs = add_input_text(load_minimal_pairs())
    pairs = pairs.assign(pred=model.predict(pairs["input_text"]), scam_score=scam_scores(model, pairs))
    passed = 0
    for pair_id, part in pairs.groupby("pair_id"):
        ok = bool((part["pred"] == part["primary_label"]).all())
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'} {pair_id} (edit: {part['edit'].iloc[0]})")
        for _, r in part.iterrows():
            mark = "ok " if r["pred"] == r["primary_label"] else "XX "
            print(f"   {mark} true={r['primary_label']:20} pred={r['pred']:20} score={r['scam_score']:.2f}  {r['input_text'][:70]}")
    print(f"\nminimal pairs passed: {passed}/{pairs['pair_id'].nunique()}")
def add_slice_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add easy-to-group columns for the slices we care about."""
    out = df.copy()
    def disguise(row) -> str:
        style = row["obfuscation_style"]
        if row["obfuscated"] is not True or pd.isna(style):
            return "none"
        return "held_out" if style in HELD_OUT_STYLES else "seen_style"

    out["disguise"] = out.apply(disguise, axis=1)
    out["stage"] = out["booking_status"].map(
        {"inquiry": "pre (inquiry)", "cancelled": "pre (cancelled)", "confirmed": "post"}).fillna("unknown")
    out["hard_neg"] = out["hard_negative"].map({True: "hard_negative", False: "normal"}).fillna("normal")
    return out

# Synthetic-data clues -> realistic-looking replacements (Lesson 2.5 Step 4).
ARTIFACT_RULES = [
    (re.compile(r"\.example\b", re.IGNORECASE), ".com"),          # reserved demo domain -> real-looking TLD
    (re.compile(r"@fakeupi\b", re.IGNORECASE), "@okaxis"),         # fake UPI bank -> a real UPI handle suffix
    (re.compile(r"(?<!\d)5((?:[ -]?\d){9})(?!\d)"), r"9\1"),       # 10-digit numbers starting with 5 -> start with 9
]


def scrub_artifacts(text: str) -> str:
    """Replace synthetic-only clues with realistic ones, so we can see if the model relied on them."""
    for pattern, replacement in ARTIFACT_RULES:
        text = pattern.sub(replacement, text)
    return text


def artifact_check(model, test: pd.DataFrame) -> None:
    """Re-score test after scrubbing synthetic clues; compare with the original test scores."""
    scrubbed = test.assign(text=test["text"].map(scrub_artifacts))
    changed = int((scrubbed["text"] != test["text"]).sum())
    scrubbed = add_input_text(scrubbed)
    pred = model.predict(scrubbed["input_text"])
    score = scam_scores(model, scrubbed)
    before = f1_score(test["primary_label"], test["pred"], labels=LABELS, average=None, zero_division=0)
    after = f1_score(test["primary_label"], pred, labels=LABELS, average=None, zero_division=0)
    print(f"messages changed by scrubbing: {changed}/{len(test)}")
    print(f"macro-F1: {before.mean():.3f} -> {after.mean():.3f}")
    print(f"ROC-AUC:  {roc_auc_score(test['is_scam'], test['scam_score']):.3f} -> {roc_auc_score(test['is_scam'], score):.3f}")
    for label, b, a in zip(SHORT, before, after):
        print(f"  {label:9} F1 {b:.3f} -> {a:.3f}")
    missed = int(((score < POLICY_LOW) & test["is_scam"]).sum())
    print(f"policy missed scams (score < {POLICY_LOW}): {missed}")
    for (_, old), new_text, new_score in zip(test.iterrows(), scrubbed["text"], score):
        if old["text"] != new_text and abs(new_score - old["scam_score"]) >= 0.10:
            print(f"  {old['scam_score']:.2f} -> {new_score:.2f} [{old['primary_label']}] {new_text[:90]}") 


def slice_table(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Per slice: size, label accuracy, scam catch rate, legit false-alarm rate, policy misses."""
    rows = []
    for value, part in df.groupby(col, dropna=False):
        scams, legit = part[part["is_scam"]], part[~part["is_scam"]]
        rows.append({
            col: value,
            "n": len(part),
            "scams": len(scams),
            "label_acc": round((part["pred"] == part["primary_label"]).mean(), 2),
            "scam_caught": f"{int((scams['pred'] != 'legit').sum())}/{len(scams)}",
            "legit_flagged": f"{int((legit['pred'] != 'legit').sum())}/{len(legit)}",
            "policy_missed": int((scams["scam_score"] < POLICY_LOW).sum()),
        })
    return pd.DataFrame(rows)
def print_confusion(y_true, y_pred) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    print(pd.DataFrame(cm, index=[f"true {s}" for s in SHORT], columns=[f"pred {s}" for s in SHORT]).to_string())


def length_floor(train: pd.DataFrame, test: pd.DataFrame) -> float:
    """Macro-F1 of the length-only model on test (the floor, re-measured on test)."""
    tr, te = add_length_features(train), add_length_features(test)
    m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    m.fit(tr[FEATURES], tr["primary_label"])
    return f1_score(te["primary_label"], m.predict(te[FEATURES]), labels=LABELS, average="macro", zero_division=0)

def main() -> None:
    train = add_input_text(load_split("train"))
    test = add_input_text(load_split("test"))
    model = build_model()
    model.fit(train["input_text"], train["primary_label"])

    pred = model.predict(test["input_text"])
    test = test.assign(pred=pred, scam_score=scam_scores(model, test), is_scam=test["primary_label"] != "legit")

    macro = f1_score(test["primary_label"], pred, labels=LABELS, average="macro", zero_division=0)
    print(f"=== TEST: macro-F1 = {macro:.3f}   (val was 0.831; length floor on test = {length_floor(train, test):.3f}) ===")
    print(classification_report(test["primary_label"], pred, labels=LABELS, digits=3, zero_division=0))
    print_confusion(test["primary_label"], pred)
    print(f"\nROC-AUC scam vs legit = {roc_auc_score(test['is_scam'], test['scam_score']):.3f}   (val was 0.834)")

    r = policy_cost(test, POLICY_LOW, POLICY_HIGH)
    print(f"\n--- frozen policy on test (allow < {POLICY_LOW}, review the rest, never block) ---")
    print(f"allowed={r['allowed']}  reviewed={r['reviewed']}  missed_scams={r['missed_scams']}  total_cost=Rs {r['total_cost']:,}")
    missed = test[(test["scam_score"] < POLICY_LOW) & test["is_scam"]]
    for _, row in missed.iterrows():
        print(f"  MISSED {row['scam_score']:.2f} [{row['primary_label']}] {row['input_text'][:100]}")

    test = add_slice_columns(test)
    for col in ["language", "hard_neg", "disguise", "stage"]:
        print(f"\n--- slice: {col} ---")
        print(slice_table(test, col).to_string(index=False))

    print("\n--- phishing messages the model labelled legit ---")
    for _, row in test[(test["primary_label"] == "phishing_link") & (test["pred"] == "legit")].iterrows():
        print(f"  {row['scam_score']:.2f} [{row['language']},{row['disguise']}] {row['input_text'][:110]}")
    print("\n--- minimal pairs (both sides must be right) ---")
    minimal_pairs_check(model)
    print("\n--- synthetic-clue check (.example / @fakeupi / numbers starting with 5) ---")
    artifact_check(model, test)
if __name__ == "__main__":
    main()