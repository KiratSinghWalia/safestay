
import argparse
import hashlib
import json
import os
from pathlib import Path
from copilot.hedge import hedge_problems
from dotenv import load_dotenv
from pydantic import ValidationError

from copilot.grounding import check_against_case
from copilot.schema import Memo

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
CACHE_DIR = ROOT / "cache" / "memos"
PROMPT_VERSION = "v3"          # bump this when you change SYSTEM, so old cached memos aren't reused
TOOL_NAME = "submit_memo"

# ---- YOUR prompt rules: edit freely, then bump PROMPT_VERSION ----
SYSTEM = """You help a trust & safety investigator review one flagged guest-host conversation.
Write an investigation memo by calling the submit_memo tool. Rules:
1. Use ONLY the messages, detector output and rules given in the case. No outside facts, no guessing.
2. Every evidence quote must be copied word for word from one message, with that message's id.
3. Cite only rule ids listed under RULES, and only violation rules (never ALLOW-xx or REVIEW-01).
   A rule being listed does NOT mean it was broken: cite it only if the messages show it.
   Cite EVERY violation rule the messages show, not only the most serious one.
   Match the exact behavior: ASKING for contact details is not SHARING them; a rule about claiming to be
   platform staff needs someone who actually claims that.
   Cite a rule only if you are sure it applies. Never cite a rule while saying it may not apply:
   put that doubt in open_questions instead.
4. The detector label is a model's guess and can be wrong. Judge from the message text.
5. Booking stage matters: contact-sharing rules apply only to inquiry or cancelled bookings.
6. Warnings, refusals, and paying inside the platform are NOT violations.
7. recommended_action: "review" if you cite any rule, otherwise "allow". Never block: a human decides.
8. confidence_basis: "evidence_found" only if a quote contains a phone number, UPI ID, email or URL;
   otherwise "wording_only".
9. If something is unclear, put it in open_questions instead of guessing.
   If confidence_basis is "wording_only", give at least one open question for the investigator.
10. Write in English. Keep quotes in their original language (Hinglish stays Hinglish).
11. summary: 2-4 short sentences, ONE fact per sentence. Don't use "only" or "just", and don't pack
    several facts into one sentence (each sentence will be fact-checked on its own).
12. open_questions are short questions for the investigator to check, not explanations of your choices."""


def render_case(case: dict) -> str:
    """The case as plain text: what the LLM actually reads."""
    lines = [f"CASE {case['case_id']}  (flagged message: {case['flagged_message_id']})", "", "MESSAGES (oldest first):"]
    for m in case["messages"]:
        d = m["detector"]
        ev = {k: v for k, v in d["evidence"].items() if v}
        lines.append(f"- [{m['message_id']}] turn {m['turn_index']}, {m['sender_role']}, booking={m['booking_status']}: "
                     f"\"{m['text']}\"")
        lines.append(f"    detector guess: {d['label']} (score {float(d['scam_score']):.2f}); extracted evidence: {ev or 'none'}")
    lines += ["", "RULES (retrieved; may or may not apply):"]
    for r in case["rules"]:
        lines.append(f"- {r['rule_id']} ({r['title']}): {r['text']}")
    a = case["always_attached"]
    lines += ["", f"REVIEW POLICY {a['id']}: {a['text']}"]
    return "\n".join(lines)


def _inline_refs(schema: dict) -> dict:
    """Pydantic puts sub-models in $defs and points to them with $ref; inline them for the tool schema."""
    defs = schema.pop("$defs", {})

    def walk(x):
        if isinstance(x, dict):
            if "$ref" in x:
                return walk(dict(defs[x["$ref"].split("/")[-1]]))
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x
    return walk(schema)


TOOL = {"name": TOOL_NAME, "description": "Submit the investigation memo.",
        "input_schema": _inline_refs(Memo.model_json_schema())}


def _cache_key(case: dict, model: str) -> str:
    blob = json.dumps({"model": model, "prompt": PROMPT_VERSION, "system": SYSTEM, "case": case},
                      sort_keys=True, default=float)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _problems(raw: dict, case: dict) -> tuple[Memo | None, list[str]]:
    try:
        memo = Memo.model_validate(raw)
    except ValidationError as e:
        return None, [f"schema: {err['loc']}: {err['msg']}" for err in e.errors()]
    return   memo, check_against_case(memo, case) + hedge_problems(memo)


def write_memo(case: dict, client=None, model: str | None = None, max_attempts: int = 3,
               use_cache: bool = True) -> dict:
    model = model or os.getenv("LLM_MODEL", "claude-haiku-5-5")
    path = CACHE_DIR / f"{_cache_key(case, model)}.json"
    if use_cache and path.exists():
        cached = json.loads(path.read_text())
        if cached.get("memo") is not None:
            _, recheck = _problems(cached["memo"], case)
            if not recheck:
                return {**cached, "cached": True}
        # cached memo fails a newer check (e.g. hedge guard) -> fall through and regenerate

    if client is None:
        import anthropic
        client = anthropic.Anthropic()                      # reads ANTHROPIC_API_KEY from env / .env

    messages = [{"role": "user", "content": render_case(case)}]
    memo, problems, attempt = None, ["no attempt"], 0
    for attempt in range(1, max_attempts + 1):
        resp = client.messages.create(model=model, max_tokens=2000, system=SYSTEM,
                                      tools=[TOOL], tool_choice={"type": "tool", "name": TOOL_NAME},
                                      messages=messages)
        call = next((b for b in resp.content if getattr(b, "type", None) == "tool_use"), None)
        if call is None:
            problems = [f"no tool call (stop_reason={resp.stop_reason})"]
            continue
        memo, problems = _problems(call.input, case)
        if not problems:
            break
        # show the LLM its own mistakes and ask again (this is the "retry" loop)
        messages += [{"role": "assistant", "content": [{"type": "tool_use", "id": call.id, "name": TOOL_NAME,
                                                        "input": call.input}]},
                     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call.id, "is_error": True,
                                                   "content": "Fix these problems and call submit_memo again:\n- "
                                                              + "\n- ".join(problems)}]}]

    result = {"memo": memo.model_dump() if memo else None, "problems": problems, "attempts": attempt,
              "model": model, "prompt_version": PROMPT_VERSION}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return {**result, "cached": False}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--message-id", default="contact_cancelled_refund_guest_hinglish_01-c1-t2")
    ap.add_argument("--show-prompt", action="store_true", help="print what the LLM reads, then stop")
    args = ap.parse_args()

    from copilot.case import TEST_PATH, build_case, load_conversations, load_jsonl
    from copilot.retrieve import RuleRetriever
    from detect.detector import Detector
    test = {r["message_id"]: r for r in load_jsonl(TEST_PATH)}
    case = build_case(test[args.message_id], load_conversations(), Detector.load(), RuleRetriever())
    if args.show_prompt:
        print(render_case(case))
        return
    print(json.dumps(write_memo(case), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()