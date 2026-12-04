
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import yaml
from pydantic import ValidationError
from data_gen.llm import call_llm
from data_gen.schema import Message, PrimaryLabel

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_KEYS = {"scenario_id", "primary_label", "booking_status", "risky_sender", "language",
                 "urgency_pressure", "obfuscated", "hard_negative", "tactic", "n_conversations"}


OUTPUT_SPEC = """

OUTPUT FORMAT (strict):
Return ONLY a JSON object, no commentary, in exactly this shape:
{"conversations": [
  {"messages": [
    {"sender_role": "guest" | "host",
     "text": "...",
     "primary_label": "phishing_link" | "off_platform_payment" | "contact_sharing" | "legit",
     "urgency_pressure": true | false,
     "obfuscated": true | false,
     "hard_negative": true | false}
  ]}
]}
Produce exactly <<N>> conversations. Label EVERY message on its own: greetings and normal
questions inside a scam conversation are "legit".
"""


def load_cards(path: Path) -> list[dict]:
    cards = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    seen = set()
    for c in cards:
        missing = REQUIRED_KEYS - c.keys()
        if missing:
            sys.exit(f"Card {c.get('scenario_id', '?')} is missing keys: {sorted(missing)}")
        if c["scenario_id"] in seen:
            sys.exit(f"Duplicate scenario_id: {c['scenario_id']}")
        seen.add(c["scenario_id"])
    return cards #loading the cards from the yaml file 


def build_prompt(template: str, card: dict) -> str:
    return template.format_map(card) + OUTPUT_SPEC.replace("<<N>>", str(card["n_conversations"])) # template + prompt from generate.txt 


def parse_json(raw: str) -> dict:
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE)
    start, end = raw.find("{"), raw.rfind("}")
    return json.loads(raw[start:end + 1]) #stripe code fences and reads only the json.


def rows_from_response(card: dict, data: dict) -> tuple[list[dict], list[dict]]: #for each conversation, builds one row per message, copying card fields 
    #(booking status, language, scenario_id, twin_of) onto it, and checks each row with Message(...) from schema.py. 
    #Then a conversation check: a scam card must actually contain that scam, and a legit card must contain no scam. One bad message rejects the whole conversation (clean beats big)
    """Turn the LLM's JSON into validated rows. Returns (good_rows, rejects)."""
    good, rejects = [], []
    for ci, conv in enumerate(data.get("conversations", [])):
        conv_id = f"{card['scenario_id']}-c{ci}"
        rows, errors = [], []
        for ti, m in enumerate(conv.get("messages", [])):
            row = {
                "message_id": f"{conv_id}-t{ti}",
                "conversation_id": conv_id,
                "turn_index": ti,
                "booking_status": card["booking_status"],
                "language": card["language"],
                "label_source": "llm",
                "scenario_id": card["scenario_id"],
                "twin_of": card.get("twin_of"),
                "obfuscation_style": "llm_native" if m.get("obfuscated") else None,
                **{k: m.get(k) for k in ("sender_role", "text", "primary_label",
                                         "urgency_pressure", "obfuscated", "hard_negative")},
            }
            try:
                rows.append(Message(**row).model_dump(mode="json"))
            except ValidationError as e:
                errors.append({"row": row, "reason": e.errors()[0]["msg"]})

        # Conversation-level check: does the conversation actually contain what the card asked for?
        labels = {r["primary_label"] for r in rows}
        target = card["primary_label"]
        if target == PrimaryLabel.LEGIT.value and labels - {"legit"}:
            errors.append({"conversation_id": conv_id, "reason": f"legit card but got {sorted(labels)}"})
        elif target != PrimaryLabel.LEGIT.value and target not in labels:
            errors.append({"conversation_id": conv_id, "reason": f"card wants {target}, got {sorted(labels)}"})

        if errors:  # one bad message spoils the conversation: keep data clean, not big
            rejects.extend(errors)
        else:
            good.extend(rows)
    return good, rejects


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
    "--scenarios",
    default=ROOT / "data_gen/scenarios.yml",
    type=Path
)

    ap.add_argument(
    "--prompt",
    default=ROOT / "data_gen/generate.txt",
    type=Path
)

    ap.add_argument(
    "--out",
    default=ROOT / "data/generated.jsonl",
    type=Path
)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    template = args.prompt.read_text(encoding="utf-8")
    cards = load_cards(args.scenarios)[: args.limit]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    reject_path = args.out.with_name("rejected.jsonl")

    done = set()
    if args.out.exists():
        done = {json.loads(line)["scenario_id"] for line in args.out.open(encoding="utf-8")}

    n_good, label_counts, reject_reasons = 0, Counter(), Counter()
    for card in cards:
        if card["scenario_id"] in done:
            print(f"skip   {card['scenario_id']} (already generated)")
            continue
        prompt = build_prompt(template, card)
        data = None
        for attempt in (1, 2):
            try:
                data = parse_json(call_llm(prompt, card))
                break
            except (json.JSONDecodeError, ValueError) as e:
                print(f"retry  {card['scenario_id']} (bad JSON: {e})")
        if data is None:
            reject_reasons["unparseable response"] += 1
            continue

        good, rejects = rows_from_response(card, data)
        with args.out.open("a", encoding="utf-8") as f:
            for r in good:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with reject_path.open("a", encoding="utf-8") as f:
            for r in rejects:
                f.write(json.dumps({"scenario_id": card["scenario_id"], **r}, ensure_ascii=False) + "\n")

        n_good += len(good)
        label_counts.update(r["primary_label"] for r in good)
        reject_reasons.update(r["reason"] for r in rejects)
        print(f"ok     {card['scenario_id']}: {len(good)} messages kept, {len(rejects)} rejects")

    print(f"\nKept {n_good} messages this run. Labels: {dict(label_counts)}")
    if reject_reasons:
        print("Reject reasons:")
        for reason, n in reject_reasons.most_common():
            print(f"  {n:>3}  {reason}")


if __name__ == "__main__":
    main()