
import argparse
import json
from collections import defaultdict

from copilot.retrieve import RuleRetriever, load_rules

GEN_PATH = "data/generated_filled.jsonl"
TEST_PATH = "data/final/test.jsonl"
# what the LLM may see about each message. NO labels: primary_label etc. are the answer key.
VISIBLE = ("message_id", "turn_index", "sender_role", "booking_status", "language", "text")


def load_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path)]


def load_conversations(path: str = GEN_PATH) -> dict[str, list[dict]]:
    convs = defaultdict(list)
    for m in load_jsonl(path):
        convs[m["conversation_id"]].append(m)
    for msgs in convs.values():
        msgs.sort(key=lambda m: m["turn_index"])
    return dict(convs)


def build_case(flagged: dict, convs: dict, detector, retriever: RuleRetriever, k: int = 3) -> dict:
    # disguised copies ("...-c4__obf") come from the original conversation ("...-c4")
    base_id = flagged["conversation_id"].split("__")[0]
    if base_id not in convs:
        raise KeyError(f"conversation {base_id!r} not found in {GEN_PATH}")

    # context = earlier turns of the original conversation + the flagged message itself.
    # Later turns are left out: at flag time, the future hasn't happened yet.
    history = [m for m in convs[base_id] if m["turn_index"] < flagged["turn_index"]]
    messages = []
    for m in history + [flagged]:
        p = detector.predict(m["text"], m["sender_role"], m["booking_status"])
        messages.append({**{f: m[f] for f in VISIBLE},
                         "detector": {"label": p["label"], "scam_score": p["scam_score"],
                                      "evidence": p["evidence"]}})

    flag_det = messages[-1]["detector"]
    hits = retriever.search(flagged["text"], flag_det["label"], flag_det["evidence"], k=k)
    by_id = {r["id"]: r for r in retriever.rules}
    return {
        "case_id": flagged["conversation_id"],
        "flagged_message_id": flagged["message_id"],
        "messages": messages,
        "retrieved_rules": [h["rule_id"] for h in hits],               # used by grounding checks
        "rules": [{**h, "title": by_id[h["rule_id"]]["title"], "text": by_id[h["rule_id"]]["text"].strip()}
                  for h in hits],
        "always_attached": {k_: by_id["REVIEW-01"][k_] for k_ in ("id", "title")} | {"text": by_id["REVIEW-01"]["text"].strip()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--message-id", default="contact_cancelled_refund_guest_hinglish_01-c1-t2")
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()

    from detect.detector import Detector
    test = {r["message_id"]: r for r in load_jsonl(TEST_PATH)}
    case = build_case(test[args.message_id], load_conversations(), Detector.load(),
                      RuleRetriever(load_rules()), args.k)
    print(json.dumps(case, indent=2, ensure_ascii=False, default=float))  # numpy numbers -> float


if __name__ == "__main__":
    main()
