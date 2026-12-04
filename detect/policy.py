
import numpy as np
import pandas as pd

from detect.data import load_split
from detect.inputs import add_input_text
from detect.tfidf_baseline import build_model

BINS = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
# Cost of ONE message's outcome, in rupees (assumptions, explained in the memo).
COSTS = {
    "missed_scam": 15000,   # avg India booking ~₹12k lost by the guest + ~₹3k support/refund/trust
    "wrong_block": 2000,    # lost commission on a ~₹12k booking (~15%) + host support time
    "review": 50,           # ~2 min of analyst time at ~₹1,500/hour
}
from sklearn.metrics import roc_auc_score
NO_BLOCK = 1.01 
def scam_scores(model, df: pd.DataFrame) -> np.ndarray:
    """Probability that a message is ANY scam = 1 - P(legit)."""
    proba = model.predict_proba(df["input_text"])
    legit_col = list(model.classes_).index("legit")
    return 1 - proba[:, legit_col]
def policy_cost(df: pd.DataFrame, low: float, high: float, costs: dict = COSTS) -> dict:
    """Allow if score < low, review if low <= score < high, block if score >= high. Return counts + total cost."""
    score, scam = df["scam_score"], df["is_scam"]
    allow, block = score < low, score >= high
    review = ~allow & ~block
    missed = int((allow & scam).sum())
    wrong_block = int((block & ~scam).sum())
    n_review = int(review.sum())
    total = (missed * costs["missed_scam"] + wrong_block * costs["wrong_block"]
             + n_review * costs["review"])
    return {"low": low, "high": high, "allowed": int(allow.sum()), "reviewed": n_review,
            "blocked": int(block.sum()), "missed_scams": missed, "wrong_blocks": wrong_block,
            "total_cost": total}


def search_policies(df: pd.DataFrame, costs: dict = COSTS) -> pd.DataFrame:
    """Try every (low, high) pair on a 0.05 grid and sort by total cost (cheapest first)."""
    grid = [round(x, 2) for x in np.arange(0.30, 1.0001, 0.05)]
    rows = [policy_cost(df, lo, hi, costs) for lo in grid for hi in grid + [NO_BLOCK] if hi >= lo]
    return pd.DataFrame(rows).sort_values(["total_cost", "reviewed"]).reset_index(drop=True)

def threshold_table(df: pd.DataFrame, thresholds) -> pd.DataFrame:
    """For each cut-off t: what happens if every message with scam_score >= t is flagged?"""
    rows = []
    n_scam, n_legit = int(df["is_scam"].sum()), int((~df["is_scam"]).sum())
    for t in thresholds:
        flagged = df["scam_score"] >= t
        caught = int((flagged & df["is_scam"]).sum())
        false_alarms = int((flagged & ~df["is_scam"]).sum())
        rows.append({
            "threshold": t,
            "flagged": int(flagged.sum()),
            "scams_caught": caught,
            "scams_missed": n_scam - caught,
            "legit_flagged": false_alarms,
            "legit_allowed": n_legit - false_alarms,
            "recall": round(caught / n_scam, 3),
            "precision": round(caught / max(int(flagged.sum()), 1), 3),
        })
    return pd.DataFrame(rows)

def score_table(df: pd.DataFrame) -> pd.DataFrame:
    """How many legit vs scam messages fall in each score bucket."""
    bucket = pd.cut(df["scam_score"], bins=BINS, include_lowest=True)
    truth = np.where(df["is_scam"], "scam", "legit")
    return pd.crosstab(bucket, truth, colnames=["truth"])

def at_real_rate(df: pd.DataFrame, low: float, high: float, fraud_rate: float, n: int = 10_000) -> dict:
    """Re-weight val results to n messages where only `fraud_rate` of them are scams.

    Uses val's per-class rates (what share of scams / legit land in each zone),
    then scales them to a realistic mix instead of val's ~50% scams.
    """
    def zone_shares(part: pd.DataFrame):
        s = part["scam_score"]
        return (s < low).mean(), ((s >= low) & (s < high)).mean(), (s >= high).mean()

    s_allow, s_review, s_block = zone_shares(df[df["is_scam"]])
    l_allow, l_review, l_block = zone_shares(df[~df["is_scam"]])
    n_scam, n_legit = n * fraud_rate, n * (1 - fraud_rate)
    reviewed = n_scam * s_review + n_legit * l_review
    return {
        "fraud_rate": fraud_rate,
        "messages": n,
        "scams": round(n_scam),
        "reviewed": round(reviewed),
        "scams_in_review": round(n_scam * s_review),
        "review_precision": round(n_scam * s_review / reviewed, 3) if reviewed else 0.0,
        "auto_allowed": round(n_scam * s_allow + n_legit * l_allow),
        "auto_blocked": round(n_scam * s_block + n_legit * l_block),
        "scams_missed": round(n_scam * s_allow),
    }


def main() -> None:
    train = add_input_text(load_split("train"))
    val = add_input_text(load_split("val"))
    model = build_model()
    model.fit(train["input_text"], train["primary_label"])
    val = val.assign(scam_score=scam_scores(model, val), is_scam=val["primary_label"] != "legit")
    best = search_policies(val).iloc[0]
    print(f"\n--- best policy (low={best['low']}, high={best['high']}) at realistic fraud rates, per 10,000 messages ---")
    real = [at_real_rate(val, best["low"], best["high"], r) for r in (0.5, 0.05, 0.01)]
    print(pd.DataFrame(real).to_string(index=False))
    print("--- val: scam score buckets (how many legit vs scam in each) ---")
    print(score_table(val).to_string())
    print("\n--- reference policies (no model needed) ---")
    refs = [("allow everything", NO_BLOCK, NO_BLOCK), ("review everything", 0.0, NO_BLOCK),
            ("block everything", 0.0, 0.0)]
    for name, lo, hi in refs:
        print(f"{name:18} total cost = Rs {policy_cost(val, lo, hi)['total_cost']:,}")
    print("\n--- 5 cheapest (low, high) policies on val ---")
    print(search_policies(val).head(5).to_string(index=False))
    print("\n--- 5 legit messages with the HIGHEST scam score (worst false alarms) ---")
    for _, r in val[~val["is_scam"]].nlargest(5, "scam_score").iterrows():
        print(f"{r['scam_score']:.2f}  {r['input_text'][:110]}")
    print("\n--- 5 scams with the LOWEST scam score (hardest to catch) ---")
    for _, r in val[val["is_scam"]].nsmallest(5, "scam_score").iterrows():
        print(f"{r['scam_score']:.2f}  [{r['primary_label']}] {r['input_text'][:100]}")

    auc = roc_auc_score(val["is_scam"], val["scam_score"])
    print(f"\nROC-AUC (scam vs legit ranking quality) = {auc:.3f}")
    print("\n--- what each cut-off would do on val ---")
    print(threshold_table(val, [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]).to_string(index=False))
if __name__ == "__main__":
    main()