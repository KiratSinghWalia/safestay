"""Replace masked phone placeholders (e.g. '98XX XXX X21') with safe synthetic numbers.

Synthetic numbers are 10 digits starting with 5. As far as we know, Indian mobile numbers
start with 6-9, so these should not belong to a real person. Each message gets its own
number (seeded by message_id, so re-runs give the same result), in a few realistic formats.

    uv run python -m data_gen.fill_numbers --in data/generated.jsonl --out data/generated_filled.jsonl
"""
import argparse
import json
import random
import re
from collections import Counter

# A run of digits/X's (optionally +91), 8-12 characters, with spaces or hyphens allowed.
CANDIDATE = re.compile(r"(?<![\w@])(?:\+91[\s-]?)?[0-9Xx](?:[ -]?[0-9Xx]){7,11}(?![\w@])")


def is_placeholder(s: str) -> bool:
    return sum(ch in "Xx" for ch in s) >= 2 and any(ch.isdigit() for ch in s)


def fake_number(rng: random.Random) -> str:
    d = "5" + "".join(str(rng.randint(0, 9)) for _ in range(9))
    return rng.choice([
        d,                              # 5123456789
        f"{d[:5]} {d[5:]}",             # 51234 56789
        f"+91 {d}",                     # +91 5123456789
        f"+91-{d[:5]}-{d[5:]}",         # +91-51234-56789
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.inp, encoding="utf-8") if l.strip()]
    changed, by_label = 0, Counter()
    for r in rows:
        rng = random.Random(r["message_id"])
        new = CANDIDATE.sub(lambda m: fake_number(rng) if is_placeholder(m.group(0)) else m.group(0), r["text"])
        if new != r["text"]:
            r["text"] = new
            changed += 1
            by_label[r["primary_label"]] += 1

    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    left = sum(bool(re.search(r"\d\s?X{2}|X{2}\s?X", r["text"])) for r in rows)
    print(f"rows: {len(rows)}   messages changed: {changed}   by label: {dict(by_label)}")
    print(f"placeholders still left (check these by hand if > 0): {left}")


if __name__ == "__main__":
    main()