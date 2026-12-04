import warnings
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from data_gen.augment import SPAN_RE, FRAUD_LABELS, apply_style
from data_gen.obfuscate import HELDOUT_STYLES, STYLES
from data_gen.schema import Message

NEAR_DUP_THRESHOLD: float = 0.85  # pairs at 0.88 were still the same message with tiny edits
LEGIT_TARGET: int = 700           # ~50/50 with scams; all hard negatives kept, rest length-matched

# ~100 test rows. Legit gets 40 because it holds two different things to measure:
# normal traffic AND hard negatives (false positives are what annoy real hosts).
TEST_QUOTAS = {
    "phishing_link": 20,
    "off_platform_payment": 20,
    "contact_sharing": 20,
    "legit": 40,
}

# Each slice needs enough rows that one mistake doesn't swing the metric wildly.
SLICE_MINIMUMS = {
    "hard_negative": 15,
    "hinglish": 30,
    "heldout_obfuscation": 10,
}
MIN_WORDS_FOR_DUP: int = 5


TEST_SCENARIOS = [
    # payment: 1 post-booking EN, 1 pre-booking Hinglish
    "pay_postbooking_failed_01",
    "pay_listing_blocked_hinglish_01",
    # contact: 1 EN, 1 cancelled + guest + Hinglish
    "contact_chat_buggy_email_01",
    "contact_cancelled_refund_guest_hinglish_01",
    # phishing: 1 post-booking EN, 1 pre-booking Hinglish
    "phish_damage_claim_form_01",
    "phish_kyc_aadhaar_hinglish_01",
    # hard negatives: one twin per scam type + anti-scam
    "hn_contact_postbooking_gate_hinglish_01",
    "hn_pay_checkout_methods_01",
    "hn_link_area_guide_01",
    "hn_anti_scam_impostor_check_01",
    # plain legit, Hinglish
    "legit_checkin_hinglish_01",
]

def load(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def save(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def slices_of(r: dict) -> set[str]:
    s = set()
    if r.get("hard_negative"):
        s.add("hard_negative")
    if r.get("language") == "hinglish":
        s.add("hinglish")
    if r.get("obfuscation_style") in HELDOUT_STYLES:
        s.add("heldout_obfuscation")
    return s


# ---------------------------------------------------------------- reporting
def print_stats(rows: list[dict], title: str) -> None:
    n = len(rows)
    print(f"\n=== {title}: {n} rows ===")
    for field in ["primary_label", "language", "booking_status", "sender_role", "obfuscation_style"]:
        c = Counter(r.get(field) for r in rows)
        print(f"{field:18s}", {k: f"{v} ({v / n:.0%})" for k, v in c.most_common()})
    hn = Counter(r["primary_label"] for r in rows if r.get("hard_negative"))
    print(f"{'hard_negative':18s}", dict(hn))
    lens = [len(r["text"].split()) for r in rows]
    print(f"{'words/message':18s} median={int(np.median(lens))} min={min(lens)} max={max(lens)}")
    # Shortcut check: does length alone predict the label?
    by_label = defaultdict(list)
    for r, L in zip(rows, lens):
        by_label[r["primary_label"]].append(L)
    print(f"{'median words/label':18s}", {k: int(np.median(v)) for k, v in by_label.items()})


def near_dup_pairs(rows: list[dict], top: int = 15) -> list[tuple[float, int, int]]:
    """Most similar pairs whose scenario_ids differ (same-scenario similarity is expected).
    Only messages with >= MIN_WORDS_FOR_DUP words are compared. Returned indices refer to `rows`."""
    keep = [k for k, r in enumerate(rows) if len(r["text"].split()) >= MIN_WORDS_FOR_DUP]
    sub = [rows[k] for k in keep]
    pairs = _near_dup_pairs(sub, top)
    return [(s, keep[a], keep[b]) for s, a, b in pairs]


def _near_dup_pairs(rows: list[dict], top: int) -> list[tuple[float, int, int]]:
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform([norm(r["text"]) for r in rows])
    S = (X @ X.T).toarray()
    np.fill_diagonal(S, 0)
    scen = np.array([r["scenario_id"] for r in rows])
    S[scen[:, None] == scen[None, :]] = 0
    i, j = np.triu_indices_from(S, k=1)
    vals = S[i, j]
    order = np.argsort(-vals)[:top] if top else np.where(vals >= NEAR_DUP_THRESHOLD)[0]
    return [(float(vals[k]), int(i[k]), int(j[k])) for k in order]


def exact_dedup(rows: list[dict]) -> list[dict]:
    seen, out = set(), []
    for r in rows:
        key = norm(r["text"])
        if key not in seen:
            seen.add(key); out.append(r)
    return out


LEN_BINS = [0, 5, 10, 15, 20, 25, 30, 40, 10_000]


def _bin(r: dict) -> int:
    n = len(r["text"].split())
    return next(i for i in range(len(LEN_BINS) - 1) if LEN_BINS[i] <= n < LEN_BINS[i + 1])


def trim_legit(rows: list[dict], rng: random.Random) -> list[dict]:
    """Keep every non-legit row and every hard negative; sample the other legit rows
    so their length distribution matches the scam messages, up to LEGIT_TARGET legit in total."""
    fraud = [r for r in rows if r["primary_label"] != "legit"]
    hard = [r for r in rows if r["primary_label"] == "legit" and r.get("hard_negative")]
    other = [r for r in rows if r["primary_label"] == "legit" and not r.get("hard_negative")]
    need = max(LEGIT_TARGET - len(hard), 0)

    fraud_share = Counter(_bin(r) for r in fraud)
    by_bin = defaultdict(list)
    for r in other:
        by_bin[_bin(r)].append(r)
    for b in by_bin.values():
        rng.shuffle(b)

    picked = []
    for b, c in fraud_share.items():
        quota = round(need * c / len(fraud))
        picked += by_bin[b][:quota]
        by_bin[b] = by_bin[b][quota:]
    # top up from the longest leftover bins if some bins ran short
    for b in sorted(by_bin, reverse=True):
        if len(picked) >= need:
            break
        picked += by_bin[b][: need - len(picked)]
    print(f"legit trimmed: {len(hard) + len(other)} -> {len(hard) + len(picked)} "
          f"({len(hard)} hard negatives kept)")
    return fraud + hard + picked


def cmd_stats(args) -> None:
    rows = load(args.inp)
    print_stats(rows, "dataset")
    exact = len(rows) - len({norm(r["text"]) for r in rows})
    print(f"\nexact duplicates (normalised text): {exact}")
    rows = exact_dedup(rows)
    print("\nTop near-duplicate pairs across DIFFERENT scenarios (use these to choose the threshold):")
    for s, a, b in near_dup_pairs(rows):
        print(f"  {s:.2f} | {rows[a]['text'][:70]!r}\n       | {rows[b]['text'][:70]!r}")


# ------------------------------------------------------------------- build
def _is_plain_legit(r: dict) -> bool:
    return r["primary_label"] == "legit" and not r.get("hard_negative")


def resolve_near_dups(rows: list[dict]) -> tuple[list[dict], list[str]]:
    """Handle near-duplicate pairs across scenarios (>= NEAR_DUP_THRESHOLD, 5+ words):
    - both plain legit (generic chit-chat like "is there a washing machine?") -> drop the second copy
    - otherwise (a scam or hard negative is involved) -> merge the two scenarios into one group,
      so the pair can never be split across train and test.
    Returns (kept_rows, group_id per kept row)."""
    parent = {r["scenario_id"]: r["scenario_id"] for r in rows}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs = near_dup_pairs(rows, top=0) if NEAR_DUP_THRESHOLD <= 1 else []
    drop, links = set(), 0
    for _, a, b in pairs:
        if a in drop or b in drop:
            continue
        if _is_plain_legit(rows[a]) and _is_plain_legit(rows[b]):
            drop.add(b)
        else:
            parent[find(rows[a]["scenario_id"])] = find(rows[b]["scenario_id"])
            links += 1
    kept = [r for k, r in enumerate(rows) if k not in drop]
    groups = [find(r["scenario_id"]) for r in kept]
    print(f"near-dup pairs >= {NEAR_DUP_THRESHOLD}: {len(pairs)}  ->  dropped {len(drop)} generic legit copies, "
          f"merged {links} scam/hard-negative pairs  ->  {len(set(groups))} groups "
          f"(from {len({r['scenario_id'] for r in rows})} scenarios)")
    return kept, groups


def heldout_copies(pool: list[dict], rng: random.Random) -> list[dict]:
    out = []
    for r in pool:
        if r["primary_label"] not in FRAUD_LABELS or r.get("obfuscated"):
            continue
        styles = sorted(s for s in HELDOUT_STYLES if SPAN_RE[STYLES[s]].search(r["text"]))
        if styles:
            st = rng.choice(styles)
            out.append(dict(r, message_id=f"{r['message_id']}__{st}",
                            conversation_id=f"{r['conversation_id']}__obf",
                            text=apply_style(r["text"], st, r["language"]),
                            obfuscated=True, obfuscation_style=st))
    return out


def pick_candidates(pool: list[dict], rng: random.Random) -> list[dict]:
    pool = pool[:]
    rng.shuffle(pool)
    left = dict(TEST_QUOTAS)
    chosen, used = [], set()
    # 1) satisfy slice minimums first, within label quotas
    for sl, need in SLICE_MINIMUMS.items():
        for k, r in enumerate(pool):
            if need <= 0:
                break
            if k not in used and sl in slices_of(r) and left.get(r["primary_label"], 0) > 0:
                chosen.append(r); used.add(k); left[r["primary_label"]] -= 1; need -= 1
        if need > 0:
            print(f"WARNING: slice '{sl}' short by {need} -- generate more of it or lower the minimum")
    # 2) fill the rest of each label quota
    for k, r in enumerate(pool):
        if k not in used and left.get(r["primary_label"], 0) > 0:
            chosen.append(r); used.add(k); left[r["primary_label"]] -= 1
    short = {k: v for k, v in left.items() if v > 0}
    if short:
        print(f"WARNING: label quotas not filled: {short}")
    return chosen


def cmd_build(args) -> None:
    if not TEST_QUOTAS or not SLICE_MINIMUMS:
        raise SystemExit("Fill TEST_QUOTAS and SLICE_MINIMUMS at the top of quality.py first.")
    rng = random.Random(args.seed)
    rows = load(args.inp)

    deduped = exact_dedup(rows)
    print(f"exact dedup: {len(rows)} -> {len(deduped)}")
    deduped = trim_legit(deduped, rng)
    print_stats(deduped, "after trimming legit")

    deduped, groups = resolve_near_dups(deduped)
    labels = [r["primary_label"] for r in deduped]
    if TEST_SCENARIOS:
        missing = set(TEST_SCENARIOS) - {r["scenario_id"] for r in deduped}
        if missing:
            raise SystemExit(f"TEST_SCENARIOS not found in data: {sorted(missing)}")
        test_groups = {g for r, g in zip(deduped, groups) if r["scenario_id"] in TEST_SCENARIOS}
        test_idx = {k for k, g in enumerate(groups) if g in test_groups}
        rest = [k for k in range(len(deduped)) if k not in test_idx]
        # stratify val on label + language + booking stage, so val isn't all one kind of card
        strata = [f"{labels[k]}|{deduped[k]['language']}|{deduped[k]['booking_status']}" for k in rest]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fold = next(StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=args.seed)
                        .split(rest, strata, [groups[k] for k in rest]))
        val_idx = {rest[k] for k in fold[1]}
    else:
        folds = list(StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=args.seed)
                     .split(deduped, labels, groups))
        test_idx, val_idx = set(folds[0][1]), set(folds[1][1])
    print(f"test pool: {len(test_idx)} rows from "
          f"{len({deduped[k]['scenario_id'] for k in test_idx})} scenarios")

    train, val, pool = [], [], []
    for k, r in enumerate(deduped):
        r = {**r, "group_id": groups[k]}
        if k in test_idx:
            pool.append(r)
        elif k in val_idx:
            val.append({**r, "split": "val"})
        else:
            train.append({**r, "split": "train"})

    pool += heldout_copies(pool, rng)
    candidates = pick_candidates(pool, rng)

    for r in train + val:
        Message(**r)
    out = Path(args.out_dir)
    save(train, out / "train.jsonl")
    save(val, out / "val.jsonl")
    save(candidates, out / "test_candidates.jsonl")

    tr_g, va_g, te_g = ({r["group_id"] for r in s} for s in (train, val, candidates))
    assert not (tr_g & te_g) and not (va_g & te_g) and not (tr_g & va_g), "group leak!"
    print_stats(train, "train"); print_stats(val, "val"); print_stats(candidates, "test candidates")
    print(f"\nslice counts in test candidates: {Counter(s for r in candidates for s in slices_of(r))}")
    print(f"\nNext: uv run python -m data_gen.label_cli --in {out / 'test_candidates.jsonl'} --out {out / 'test.jsonl'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("stats", "build"):
        p = sub.add_parser(name)
        p.add_argument("--in", dest="inp", required=True)
        p.add_argument("--seed", type=int, default=42)
        if name == "build":
            p.add_argument("--out-dir", default="data/final")
    args = ap.parse_args()
    {"stats": cmd_stats, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    main()