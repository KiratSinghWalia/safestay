"""Lesson 1.6: blind hand-labeling of test candidates.

You see the message and its context, NOT the generator's label. You type your own.
Afterwards it compares your labels with the LLM's and writes the verified test set.

    uv run python -m data_gen.label_cli --in data/final/test_candidates.jsonl --out data/final/test.jsonl

Progress is saved after every row, so you can quit (q) and resume any time.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from data_gen.schema import Message

KEYS = {"p": "phishing_link", "m": "off_platform_payment", "c": "contact_sharing", "l": "legit"}


def make_row(r: dict, ans: str) -> dict:
    human = KEYS[ans[0]]
    new = dict(r, llm_label=r["primary_label"], primary_label=human,
               urgency_pressure="u" in ans, label_source="human", split="test")
    if human != "legit":
        new["hard_negative"] = False
    Message(**new)  # raises if your label breaks a taxonomy rule
    return new


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.inp, encoding="utf-8") if l.strip()]
    progress_path = Path(args.out).with_suffix(".progress.json")
    done = json.loads(progress_path.read_text()) if progress_path.exists() else {}

    todo = [r for r in rows if r["message_id"] not in done]
    print(f"{len(done)} done, {len(todo)} to go.  Keys: p=phishing m=payment c=contact l=legit  "
          f"+u for urgency (e.g. 'mu'),  s=skip/unsure,  q=quit\n")
    for i, r in enumerate(todo, 1):
        print(f"[{len(done) + 1}/{len(rows)}]  sender={r['sender_role']}  booking={r['booking_status']}  "
              f"lang={r['language']}")
        print(f"   {r['text']}\n")
        while True:
            ans = input("label> ").strip().lower()
            if ans == "q":
                progress_path.write_text(json.dumps(done))
                print("saved, bye"); return
            if ans == "s":
                break
            if ans and ans[0] in KEYS and set(ans[1:]) <= {"u"}:
                try:
                    make_row(r, ans)
                    break
                except ValueError as e:
                    print(f"  breaks a taxonomy rule: {e}")
                    continue
            print("  ?  use p/m/c/l (optionally +u), s or q")
        done[r["message_id"]] = ans
        progress_path.write_text(json.dumps(done))

    # ---- compare + write
    by_id = {r["message_id"]: r for r in rows}
    final, agree, conf = [], 0, Counter()
    skipped = [mid for mid, a in done.items() if a == "s"]
    for mid, ans in done.items():
        if ans == "s":
            continue
        r = by_id[mid]
        new = make_row(r, ans)
        conf[(r["primary_label"], new["primary_label"])] += 1
        agree += new["primary_label"] == r["primary_label"]
        final.append(new)

    with open(args.out, "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(final)
    print(f"\nwrote {n} verified rows to {args.out}   (skipped as unsure: {len(skipped)})")
    print(f"LLM-vs-you agreement: {agree}/{n} = {agree / max(n, 1):.1%}")
    print("disagreements (llm -> you):")
    for (llm, hum), c in conf.most_common():
        if llm != hum:
            print(f"   {llm:22s} -> {hum:22s} {c}")


if __name__ == "__main__":
    main()
