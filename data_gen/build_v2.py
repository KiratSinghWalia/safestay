
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "data" / "final"
NEW = ROOT / "data" / "generated_v2_aug.jsonl"

# AI-drafted split decisions (you own these)
VAL_CARDS = {"pay_split_cash_en_v2", "contact_guest_shares_insta_hi_v2",
             "phish_relogin_hi_v2", "legit_hn_refund_policy_en_v2"}   # one per label, both languages
TEST2_PER_CARD = 20          # 6 holdout cards -> 120 rows to label blind
SEED = 42

BAD = re.compile(r"\[(?:PHONE|UPI|EMAIL|LINK)\]|\.example\b|fakeupi", re.I)


def norm(t: str) -> str:
    return re.sub(r"\W+", " ", t.lower()).strip()


def read(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def write(p: Path, rows: list[dict]) -> None:
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main() -> None:
    rng = random.Random(SEED)
    old_train, old_val = read(FINAL / "train.jsonl"), read(FINAL / "val.jsonl")
    old_test = read(FINAL / "test.jsonl")
    seen = {norm(r["text"]) for r in old_train + old_val + old_test}

    kept, dropped = [], Counter()
    for r in read(NEW):
        n = norm(r["text"])
        if BAD.search(r["text"]):
            dropped["leftover placeholder/.example/fakeupi"] += 1; continue
        if len(n) < 2:
            dropped["empty"] += 1; continue
        if n in seen:
            dropped["duplicate text"] += 1; continue
        seen.add(n)
        sid = r["scenario_id"]
        r["group_id"] = sid
        r["split"] = "test2" if sid.endswith("_t2") else ("val" if sid in VAL_CARDS else "train")
        kept.append(r)

    by_split = defaultdict(list)
    for r in kept:
        by_split[r["split"]].append(r)

    # test-2 candidates: TEST2_PER_CARD per holdout card, at most 1 row per conversation first
    pool = defaultdict(list)
    for r in by_split["test2"]:
        pool[r["scenario_id"]].append(r)
    cands = []
    for sid, rows in sorted(pool.items()):
        rng.shuffle(rows)
        by_conv, picked = set(), []
        for r in rows:                                   # spread over conversations first
            if r["conversation_id"] not in by_conv and len(picked) < TEST2_PER_CARD:
                picked.append(r); by_conv.add(r["conversation_id"])
        for r in rows:                                   # top up if a card has few conversations
            if len(picked) >= TEST2_PER_CARD:
                break
            if r not in picked:
                picked.append(r)
        cands += picked
    rng.shuffle(cands)

    write(FINAL / "train_v2.jsonl", old_train + by_split["train"])
    write(FINAL / "val_v2.jsonl", old_val + by_split["val"])
    write(FINAL / "test2_candidates.jsonl", cands)

    def mix(rows):
        return dict(Counter(r["primary_label"] for r in rows))
    print(f"new rows kept {len(kept)} | dropped {dict(dropped) or 'none'}")
    print(f"train_v2 {len(old_train)} + {len(by_split['train'])} new  labels {mix(by_split['train'])}")
    print(f"val_v2   {len(old_val)} + {len(by_split['val'])} new  labels {mix(by_split['val'])}")
    print(f"test2 pool {len(by_split['test2'])} rows from {len(pool)} cards -> {len(cands)} candidates "
          f"(LLM labels {mix(cands)}; you label them blind)")
    lang = Counter((r["split"], r.get("language")) for r in kept)
    print("language by split:", {f"{s}/{l}": n for (s, l), n in sorted(lang.items())})


if __name__ == "__main__":
    main()
