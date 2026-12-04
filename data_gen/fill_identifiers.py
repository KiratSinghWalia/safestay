
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter

NAMES = ["ritu", "arjun", "meera", "kabir", "sana", "devan", "isha", "rohan", "tara", "vikram", "neha",
         "farhan", "pooja", "aman", "zoya", "nikhil", "divya", "karan", "anjali", "yash", "lakshmi",
         "imran", "priya", "sahil", "naina", "joseph", "harleen", "gopal", "rhea", "tenzin"]
PLACES = ["goa", "manali", "ooty", "jaipur", "kochi", "pune", "shimla", "udaipur", "coorg", "rishikesh",
          "alibaug", "munnar", "bandra", "indiranagar", "lonavala", "kasol", "puducherry", "varkala"]
UPI_SUFFIX = ["payvault", "kwikpay", "trubnk", "neobnk", "zippay", "upinest", "quikbnk", "paymitra"]
MAIL_DOMAIN = ["mailnest.in", "inboxly.co", "postbox9.com", "letterbay.in", "zapmail.co", "chitthi.net"]
LINK_A = ["stay", "guest", "host", "book", "room", "trip", "villa", "home", "nest", "casa"]
LINK_B = ["verify", "secure", "claim", "refund", "kyc", "pay", "help", "desk", "docs", "portal",
          "check", "guide", "info", "connect"]
TLD = [".in", ".co.in", ".online", ".site", ".info", ".live", ".co", ".net"]

PH = re.compile(r"\[(PHONE|UPI|EMAIL|LINK)\]")
LEFTOVER = {"example_domain": re.compile(r"\.example\b"), "fakeupi": re.compile(r"fakeupi"),
            "x_masked_number": re.compile(r"\b\d{2}X{2,}[\sX\d]{3,}\b"),
            "unfilled_placeholder": re.compile(r"\[(?:PHONE|UPI|EMAIL|LINK)\]")}


def phone(r: random.Random) -> str:
    d = str(r.randint(6, 9)) + "".join(str(r.randint(0, 9)) for _ in range(9))
    return r.choice([d, f"{d[:5]} {d[5:]}", f"+91 {d}", f"+91-{d[:5]}-{d[5:]}", f"0{d}"])


def handle(r: random.Random) -> str:
    n, p = r.choice(NAMES), r.choice(PLACES)
    return r.choice([n, f"{n}.{p}", f"{n}{r.randint(1, 99)}", f"{p}.{n}", f"{n}_{p}stays", f"{n}.host"])


def value(kind: str, r: random.Random) -> str:
    if kind == "PHONE":
        return phone(r)
    if kind == "UPI":
        return f"{handle(r)}@{r.choice(UPI_SUFFIX)}"
    if kind == "EMAIL":
        return f"{handle(r)}@{r.choice(MAIL_DOMAIN)}"
    path = "".join(r.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(r.randint(3, 6)))
    dom = f"{r.choice(LINK_A)}-{r.choice(LINK_B)}{r.choice(TLD)}"
    return r.choice([f"{dom}/{path}", f"https://{dom}/{path}", f"www.{dom}/{path}", dom])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    r = random.Random(args.seed)

    per_conv: dict[str, dict[str, str]] = {}
    filled, leftovers, rows = Counter(), Counter(), []
    for row in map(json.loads, open(args.inp, encoding="utf-8")):
        conv = per_conv.setdefault(row.get("conversation_id", row["message_id"]), {})

        def sub(m):
            kind = m.group(1)
            filled[kind] += 1
            if kind not in conv:
                conv[kind] = value(kind, r)
            return conv[kind]
        row["text"] = PH.sub(sub, row["text"])
        for name, rx in LEFTOVER.items():
            if rx.search(row["text"]):
                leftovers[name] += 1
        rows.append(row)

    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    print(f"rows {len(rows)} | filled {dict(filled)} | leftovers {dict(leftovers) or 'none'} -> {args.out}")


if __name__ == "__main__":
    main()
