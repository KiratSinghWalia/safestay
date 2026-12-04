

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from data_gen.obfuscate import (
    OBFUSCATE_LEGIT, STYLES, TRAIN_STYLES,
    digits_to_words, leet, space_out, spell_at_dot, vary_spelling,
)
from data_gen.schema import Message

PHONE_RE = re.compile(r"(?:\+91[\s-]?)?\d(?:[\s-]?\d){9}")
HANDLE_RE = re.compile(r"[\w.\-]+@[\w\-]+(?:\.[\w\-]+)*")
KEYWORD_RE = re.compile(
    r"\b(whats\s?app|telegram|gpay|google\s?pay|phonepe|paytm|upi|instagram|insta)\b",
    re.IGNORECASE,
)
SPAN_RE = {"phone": PHONE_RE, "handle": HANDLE_RE, "keyword": KEYWORD_RE}
FRAUD_LABELS = {"contact_sharing", "off_platform_payment", "phishing_link"}


def apply_style(text: str, style: str, lang: str) -> str:
    num_lang = "hi" if lang in ("hi", "hinglish") else "en"
    fn = {
        "number_words": lambda s: digits_to_words(s, num_lang),
        "spaced_digits": lambda s: space_out(s, " "),
        "spaced_keyword": lambda s: space_out(s, "."),
        "at_dot": spell_at_dot,
        "leet_keyword": leet,
    }[style]
    return SPAN_RE[STYLES[style]].sub(lambda m: fn(m.group(0)), text)


def applicable_styles(text: str) -> list[str]:
    return sorted(s for s in TRAIN_STYLES if SPAN_RE[STYLES[s]].search(text))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--obf-rate", type=float, default=0.4, help="share of eligible rows to obfuscate")
    ap.add_argument("--spell-rate", type=float, default=0.3, help="share of Hinglish rows to re-spell")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not TRAIN_STYLES:
        sys.exit("TRAIN_STYLES is empty -- fill it in obfuscate.py first.")

    rng = random.Random(args.seed)
    rows = [json.loads(line) for line in open(args.inp, encoding="utf-8") if line.strip()]
    new_rows, style_count, label_count = [], Counter(), Counter()

    for row in rows:
        if row.get("split") == "test":
            continue
        label_ok = row["primary_label"] in FRAUD_LABELS or OBFUSCATE_LEGIT

        styles = applicable_styles(row["text"]) if label_ok else []
        if styles and rng.random() < args.obf_rate:
            style = rng.choice(styles)
            new = dict(row,
                       message_id=f"{row['message_id']}__{style}",
                       conversation_id=f"{row['conversation_id']}__obf",
                       text=apply_style(row["text"], style, row["language"]),
                       obfuscated=True,
                       obfuscation_style=style)
            new_rows.append(new)
            style_count[style] += 1
            label_count[row["primary_label"]] += 1

        if row["language"] == "hinglish" and rng.random() < args.spell_rate:
            text = vary_spelling(row["text"], rng)
            if text != row["text"]:
                new_rows.append(dict(row,
                                     message_id=f"{row['message_id']}__spell",
                                     conversation_id=f"{row['conversation_id']}__spell",
                                     text=text))
                style_count["spelling_variant"] += 1

    for r in new_rows:
        Message(**r)  # fails loudly if a copy breaks a schema/taxonomy rule

    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows + new_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"original rows: {len(rows)}   new rows: {len(new_rows)}   total: {len(rows) + len(new_rows)}")
    print("by style:", dict(style_count))
    print("obfuscated copies by label:", dict(label_count))


if __name__ == "__main__":
    main()
