
import argparse
import json
import re

from pydantic import BaseModel

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])|;\s+")


class Claim(BaseModel):
    claim_id: str                 # c1, c2, ...
    source: str                   # "summary" or "rule:PAY-01"
    text: str                     # the hypothesis to check
    premise_message_ids: list[str]
    premise_rule_ids: list[str] = []


def split_sentences(text: str) -> list[str]:
    return [s.strip().rstrip(".") + "." for s in SENT_SPLIT.split(text) if len(s.strip()) > 3]


def split_memo(memo: dict, case: dict) -> list[Claim]:
    all_ids = [m["message_id"] for m in case["messages"]]
    claims = []
    for s in split_sentences(memo["summary"]):
        claims.append(Claim(claim_id="", source="summary", text=s, premise_message_ids=all_ids))
    for r in memo["rules"]:
        claims.append(Claim(claim_id="", source=f"rule:{r['rule_id']}", text=r["why"],
                            premise_message_ids=r["message_ids"], premise_rule_ids=[r["rule_id"]]))
    for i, c in enumerate(claims, 1):
        c.claim_id = f"c{i}"
    return claims


def premise_text(claim: Claim, case: dict) -> str:
    """What the fact-checker reads before judging the claim (used in 3.6)."""
    msgs = {m["message_id"]: m for m in case["messages"]}
    rules = {r["rule_id"]: r for r in case["rules"]}
    parts = [f"{msgs[i]['sender_role'].capitalize()} ({msgs[i]['booking_status']} booking): {msgs[i]['text']}"
             for i in claim.premise_message_ids if i in msgs]
    parts += [f"Policy {rid}: {rules[rid]['text']}" for rid in claim.premise_rule_ids if rid in rules]
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--memo-file", default="reports/ch3_memos.jsonl")
    ap.add_argument("--row", type=int, default=0)
    args = ap.parse_args()
    row = [json.loads(line) for line in open(args.memo_file)][args.row]
    print("case:", row["message_id"], "| truth:", row["true_label"], "\n")
    for c in split_memo(row["memo"], row["case"]):
        print(f"[{c.claim_id}] ({c.source}) {c.text}")
        print("   premise:", premise_text(c, row["case"]).replace("\n", "\n            "), "\n")


if __name__ == "__main__":
    main()