
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from copilot.case import TEST_PATH, build_case, load_conversations, load_jsonl
from copilot.memo_agent import write_memo
from copilot.retrieve import RuleRetriever


def pick_flagged(rows, detector, per_group: int, seed: int):
    flagged, missed = [], []
    for r in rows:
        p = detector.predict(r["text"], r["sender_role"], r["booking_status"])
        (flagged if p["action"] != "allow" else missed).append(r)
    groups = defaultdict(list)
    for r in flagged:
        groups[(r["primary_label"], r["language"])].append(r)
    rng = random.Random(seed)
    sample = []
    for key in sorted(groups):
        sample += rng.sample(groups[key], min(per_group, len(groups[key])))
    return sample, flagged, missed


def run(sample, convs, detector, retriever, client=None) -> list[dict]:
    out = []
    for r in sample:
        case = build_case(r, convs, detector, retriever)
        res = write_memo(case, client=client)
        memo = res["memo"] or {}
        out.append({
            "message_id": r["message_id"], "language": r["language"],
            "true_label": r["primary_label"],                       # for evaluation only
            "detector_label": case["messages"][-1]["detector"]["label"],
            "retrieved_rules": case["retrieved_rules"],
            "memo_rules": [x["rule_id"] for x in memo.get("rules", [])],
            "memo_action": memo.get("recommended_action"),
            "problems": res["problems"], "attempts": res["attempts"], "cached": res["cached"],
            "memo": res["memo"], "case": case,
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-group", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="reports/ch3_memos.jsonl")
    args = ap.parse_args()

    from detect.detector import Detector
    det = Detector.load()
    rows = load_jsonl(TEST_PATH)
    sample, flagged, missed = pick_flagged(rows, det, args.per_group, args.seed)
    pinned = Path("data/memo_sample_ids.txt")
    if pinned.exists():   # fixed evaluation set: same messages for every detector version
        ids = [l.strip() for l in pinned.read_text().splitlines() if l.strip()]
        flagged_ids = {r["message_id"] for r in flagged}
        by_id = {r["message_id"]: r for r in rows}
        not_flagged = [i for i in ids if i not in flagged_ids]
        sample = [by_id[i] for i in ids if i in flagged_ids]
        print(f"pinned sample: {len(ids)} ids, {len(sample)} flagged now; NOT flagged by this detector: {not_flagged or 'none'}")
    missed_scams = sum(r["primary_label"] != "legit" for r in missed)
    print(f"test messages: {len(rows)} | flagged: {len(flagged)} | not flagged: {len(missed)} "
          f"({missed_scams} of them scams the copilot will never see) | sample: {len(sample)}\n")

    results = run(sample, load_conversations(), det, RuleRetriever())

    Path(args.out).parent.mkdir(exist_ok=True)
    with open(args.out, "w") as f:
        for x in results:
            f.write(json.dumps(x, ensure_ascii=False, default=float) + "\n")

    print(f"{'message':<46}{'lang':<9}{'truth':<22}{'detector':<22}{'memo rules':<24}{'action':<8}{'probs'}")
    for x in results:
        print(f"{x['message_id'][:45]:<46}{x['language']:<9}{x['true_label']:<22}{x['detector_label']:<22}"
              f"{','.join(x['memo_rules']) or '-':<24}{str(x['memo_action']):<8}{len(x['problems'])}")
    ok = sum((x["true_label"] == "legit") == (x["memo_action"] == "allow") for x in results)
    print(f"\naction matches truth (legit->allow, scam->review): {ok}/{len(results)} | "
          f"memos with problems after retries: {sum(bool(x['problems']) for x in results)} | saved -> {args.out}")


if __name__ == "__main__":
    main()