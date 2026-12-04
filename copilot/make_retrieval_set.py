
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import yaml

# Messages we already discussed in Lesson 3.1: always include them.
ALWAYS_INCLUDE = [
    "hn_pay_checkout_methods_01-c8-t1",
    "hn_contact_postbooking_gate_hinglish_01-c4-t3__spaced_digits",
    "contact_cancelled_refund_guest_hinglish_01-c1-t2",
]


def load_rules(path: Path) -> list[dict]:
    return yaml.safe_load(path.read_text())["rules"]


def candidates_for(label: str, rules: list[dict]) -> list[str]:
    """Rule ids in the same category as the human label: a short menu to choose from."""
    return [r["id"] for r in rules if r["category"] == label]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/final/test.jsonl")
    ap.add_argument("--rules", default="policy/rules.yml")
    ap.add_argument("--out", default="data/retrieval_eval.jsonl")
    ap.add_argument("--per-group", type=int, default=3, help="messages per (label, language)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists. Not overwriting your labels.")

    rules = load_rules(Path(args.rules))
    rows = [json.loads(line) for line in open(args.test)]
    by_id = {r["message_id"]: r for r in rows}

    # stratified sample: same number per (label, language), fixed seed -> repeatable
    groups = defaultdict(list)
    for r in rows:
        groups[(r["primary_label"], r["language"])].append(r)
    rng = random.Random(args.seed)
    picked = [by_id[m] for m in ALWAYS_INCLUDE if m in by_id]
    for key in sorted(groups):
        pool = [r for r in groups[key] if r["message_id"] not in ALWAYS_INCLUDE]
        picked += rng.sample(pool, min(args.per_group, len(pool)))

    with out.open("w") as f:
        for r in picked:
            f.write(json.dumps({
                "message_id": r["message_id"],
                "sender_role": r["sender_role"],
                "booking_status": r["booking_status"],
                "language": r["language"],
                "primary_label": r["primary_label"],
                "text": r["text"],
                "candidate_rules": candidates_for(r["primary_label"], rules),
                "expected_rules": [],   # <- YOU fill this: the rule id(s) a good search must find
            }, ensure_ascii=False) + "\n")

    print(f"wrote {len(picked)} rows -> {out}")
    missing = [m for m in ALWAYS_INCLUDE if m not in by_id]
    if missing:
        print("not found in test set:", missing)


if __name__ == "__main__":
    main()