
import argparse
import json
import re
from collections import Counter

from copilot.claims import premise_text, split_memo
from copilot.retrieve import load_rules

THRESHOLD = 0.5
EVID = r"(phone|number|upi|e-?mail|link|url)s?"
# a negation word, then at most 4 words, then an evidence word: "No phone", "neither message contains a phone"
NEG_EVIDENCE = re.compile(rf"\b(no|not|without|neither|nor|none)\b(\W+\w+){{0,4}}?\W+{EVID}\b", re.I)
WORDING = re.compile(r"\bwording[- ]?(based|only)\b", re.I)


def is_evidence_claim(text: str) -> bool:
    """'No phone number, UPI ID, email or link appears' / 'the request is wording-based only'."""
    return bool(WORDING.search(text) or NEG_EVIDENCE.search(text))


def case_has_hard_evidence(case: dict) -> bool:
    return any(items for m in case["messages"] for items in m["detector"]["evidence"].values())


def nli_verdict(probs: dict, threshold: float = THRESHOLD) -> str:
    if probs["entailment"] >= threshold:
        return "supported"
    if probs["contradiction"] >= threshold:
        return "contradicted"
    return "unsupported"


def _messages_only(ids: list[str], case: dict) -> str:
    msgs = {m["message_id"]: m for m in case["messages"]}
    return "\n".join(f"{msgs[i]['sender_role'].capitalize()}: {msgs[i]['text']}" for i in ids if i in msgs)


def verify_memo(memo: dict, case: dict, nli, rules: dict | None = None, threshold: float = THRESHOLD) -> list[dict]:
    rules = rules or {r["id"]: r for r in load_rules()}
    msgs = {m["message_id"]: m for m in case["messages"]}
    hard = case_has_hard_evidence(case)
    out, to_nli = [], []
    for c in split_memo(memo, case):
        row = {"claim_id": c.claim_id, "source": c.source, "text": c.text}
        if c.source.startswith("rule:"):
            rule = rules.get(c.premise_rule_ids[0], {})
            stages = {msgs[i]["booking_status"] for i in c.premise_message_ids if i in msgs}
            if "check" not in rule:
                row |= {"method": "rule_check", "verdict": "unsupported", "probs": None,
                        "note": "no check sentence for this rule"}
            elif stages and not stages & set(rule["stages"]):
                row |= {"method": "rule_check", "verdict": "contradicted", "probs": None,
                        "note": f"rule applies to {rule['stages']}, message stage is {sorted(stages)}"}
            else:
                row |= {"method": "rule_check", "hypothesis": rule["check"],
                        "premise": _messages_only(c.premise_message_ids, case)}
                to_nli.append(row)
        elif is_evidence_claim(c.text):
            # every such claim asserts "no hard evidence": true exactly when the extractor found none
            row |= {"method": "evidence_check", "verdict": "contradicted" if hard else "supported", "probs": None}
        else:
            row |= {"method": "nli", "hypothesis": c.text, "premise": premise_text(c, case)}
            to_nli.append(row)
        out.append(row)
    if to_nli:
        for row, probs in zip(to_nli, nli.predict([(r["premise"], r["hypothesis"]) for r in to_nli])):
            row |= {"probs": probs, "verdict": nli_verdict(probs, threshold)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--memos", default="reports/ch3_memos.jsonl")
    ap.add_argument("--out", default="reports/ch3_verification.jsonl")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    args = ap.parse_args()

    from copilot.nli import NLIChecker
    nli = NLIChecker()
    rules = {r["id"]: r for r in load_rules()}
    rows = [json.loads(line) for line in open(args.memos)]
    total = Counter()
    with open(args.out, "w") as f:
        for r in rows:
            if not r["memo"]:
                continue
            verdicts = verify_memo(r["memo"], r["case"], nli, rules, args.threshold)
            f.write(json.dumps({"message_id": r["message_id"], "language": r["language"],
                                "true_label": r["true_label"], "verdicts": verdicts}, ensure_ascii=False) + "\n")
            print(f"\n=== {r['message_id']}  ({r['language']}, truth: {r['true_label']})")
            for v in verdicts:
                mark = {"supported": "✅", "unsupported": "❓", "contradicted": "❌"}[v["verdict"]]
                score = f" e={v['probs']['entailment']:.2f} c={v['probs']['contradiction']:.2f}" if v.get("probs") else ""
                print(f"  {mark} [{v['claim_id']}] {v['method']:<14}{score:<16} {v['text'][:100]}")
                total[(v["method"], v["verdict"])] += 1
    print("\nTOTAL")
    for (method, verdict), n in sorted(total.items()):
        print(f"  {method:<15}{verdict:<14}{n}")
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()