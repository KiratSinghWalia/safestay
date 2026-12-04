
from __future__ import annotations

import argparse
import json
from pathlib import Path

from detect.detector import Detector

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# ASSUMPTIONS (AI-drafted: you own these; change and re-run)
# ---------------------------------------------------------------------------
A = {
    "messages": 10_000,
    "fraud_rate": 0.01,              # 1% of messages are scams
    "cost_missed_scam": 15_000,      # Rs, from Chapter 2
    "cost_wrong_block": 2_000,       # Rs, from Chapter 2 (we never auto-block, so only via reviewer error)
    "cost_review": 50,               # Rs per review WITHOUT a memo (Chapter 2)
    "minutes_no_memo": 6.0,          # read thread, find evidence, look up policy
    "minutes_with_memo": 3.0,        # read memo, check marks, confirm evidence
    "llm_cost_per_memo": 1.0,        # Rs, Claude Haiku memo incl. retries (rough)
    "reviewer_false_block_rate": 0.0,  # share of reviewed legit messages wrongly blocked
}
REVIEW_MISS_RATES = [0.0, 0.10, 0.20]   # share of flagged scams a reviewer fails to stop


def detector_rates() -> dict:
    """Test-1 rates at the detector's own cutoff: allow_below in artifacts/detector_meta.json."""
    det = Detector.load()
    scam_hit = scam_n = legit_hit = legit_n = 0
    for r in map(json.loads, open(ROOT / "data/final/test.jsonl")):
        flagged = det.predict(r["text"], r["sender_role"], r["booking_status"])["scam_score"] >= det.allow_below
        if r["primary_label"] == "legit":
            legit_n += 1; legit_hit += flagged
        else:
            scam_n += 1; scam_hit += flagged
    return {"threshold": det.allow_below, "scams": scam_n, "scams_flagged": scam_hit, "legit": legit_n, "legit_flagged": legit_hit,
            "tpr": scam_hit / scam_n, "fpr": legit_hit / legit_n}


def scenario(tpr: float, fpr: float, miss: float, minutes: float | None, llm: float) -> dict:
    n, p = A["messages"], A["fraud_rate"]
    scams, legit = n * p, n * (1 - p)
    if minutes is None:                      # no system: nobody reviews anything
        return {"queue": 0, "missed_scams": scams, "review_hours": 0,
                "cost_missed": scams * A["cost_missed_scam"], "cost_review": 0, "cost_wrong_block": 0,
                "cost_llm": 0, "total": scams * A["cost_missed_scam"]}
    rupees_per_min = A["cost_review"] / A["minutes_no_memo"]
    q_scam, q_legit = scams * tpr, legit * fpr
    queue = q_scam + q_legit
    missed = scams * (1 - tpr) + q_scam * miss
    out = {
        "queue": queue,
        "queue_precision": q_scam / queue if queue else 0,
        "missed_scams": missed,
        "review_hours": queue * minutes / 60,
        "cost_missed": missed * A["cost_missed_scam"],
        "cost_review": queue * minutes * rupees_per_min,
        "cost_wrong_block": q_legit * A["reviewer_false_block_rate"] * A["cost_wrong_block"],
        "cost_llm": queue * llm,
    }
    out["total"] = out["cost_missed"] + out["cost_review"] + out["cost_wrong_block"] + out["cost_llm"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tpr", type=float, help="override scam catch rate (e.g. the clues-removed number)")
    ap.add_argument("--fpr", type=float, help="override legit flag rate")
    args = ap.parse_args()

    rates = detector_rates()
    tpr = args.tpr if args.tpr is not None else rates["tpr"]
    fpr = args.fpr if args.fpr is not None else rates["fpr"]

    results = {"assumptions": A, "test_rates": rates, "used": {"tpr": tpr, "fpr": fpr}, "by_review_miss_rate": {}}
    nothing = scenario(tpr, fpr, 0, None, 0)
    print(f"test set: {rates['scams_flagged']}/{rates['scams']} scams flagged, "
          f"{rates['legit_flagged']}/{rates['legit']} legit flagged -> using TPR {tpr:.2f}, FPR {fpr:.2f}")
    print(f"per {A['messages']:,} messages at {A['fraud_rate']:.0%} fraud: "
          f"{A['messages']*A['fraud_rate']:.0f} scams, {A['messages']*(1-A['fraud_rate']):.0f} legit\n")
    hdr = f"{'reviewer miss':>13} | {'setup':<22} {'queue':>6} {'hours':>6} {'missed':>6} {'total Rs':>11}"
    print(hdr); print("-" * len(hdr))
    for miss in REVIEW_MISS_RATES:
        no_memo = scenario(tpr, fpr, miss, A["minutes_no_memo"], 0)
        memo = scenario(tpr, fpr, miss, A["minutes_with_memo"], A["llm_cost_per_memo"])
        results["by_review_miss_rate"][str(miss)] = {"no_system": nothing, "detector_only": no_memo,
                                                      "detector_plus_copilot": memo,
                                                      "copilot_saves_rs": no_memo["total"] - memo["total"],
                                                      "copilot_saves_hours": no_memo["review_hours"] - memo["review_hours"]}
        for name, s in [("no system", nothing), ("detector + human", no_memo), ("detector + copilot", memo)]:
            print(f"{miss:>13.0%} | {name:<22} {s['queue']:>6.0f} {s['review_hours']:>6.0f} "
                  f"{s['missed_scams']:>6.1f} {s['total']:>11,.0f}")
        print(f"{'':>13} | copilot saves Rs {no_memo['total']-memo['total']:,.0f} and "
              f"{no_memo['review_hours']-memo['review_hours']:.0f} reviewer-hours; queue precision "
              f"{memo['queue_precision']:.1%}\n")
    out = ROOT / "reports/ch4_costs.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"saved -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
