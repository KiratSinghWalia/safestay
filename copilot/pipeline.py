
import argparse
import json
from pathlib import Path

from copilot.case import TEST_PATH, build_case, load_conversations, load_jsonl
from copilot.memo_agent import write_memo
from copilot.retrieve import RuleRetriever, load_rules
from copilot.verify import verify_memo


class Copilot:
    def __init__(self, nli=None, client=None):
        from detect.detector import Detector
        self.detector = Detector.load()
        self.rules = {r["id"]: r for r in load_rules()}
        self.retriever = RuleRetriever(list(self.rules.values()))
        self.convs = load_conversations()
        self.messages = {r["message_id"]: r for r in load_jsonl(TEST_PATH)}
        self.client = client
        self._nli = nli

    @property
    def nli(self):
        if self._nli is None:                      # ~1 GB model: load only when first needed
            from copilot.nli import NLIChecker
            self._nli = NLIChecker()
        return self._nli

    def run(self, message_id: str, verify: bool = True) -> dict:
        flagged = self.messages[message_id]
        case = build_case(flagged, self.convs, self.detector, self.retriever)
        res = write_memo(case, client=self.client)
        verification = (verify_memo(res["memo"], case, self.nli, self.rules)
                        if verify and res["memo"] else [])
        return {"message_id": message_id,
                "detector_output": case["messages"][-1]["detector"],
                "retrieved_rules": case["rules"],
                "memo": res["memo"], "problems": res["problems"], "attempts": res["attempts"],
                "verification": verification, "case": case}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--message-id", default="contact_chat_buggy_email_01-c8-t3")
    ap.add_argument("--save", action="store_true", help="write reports/examples/<message_id>.json")
    args = ap.parse_args()
    out = Copilot().run(args.message_id)
    m = out["memo"] or {}
    print(f"detector: {out['detector_output']['label']} ({float(out['detector_output']['scam_score']):.2f})")
    print(f"rules retrieved: {[r['rule_id'] for r in out['retrieved_rules']]}")
    print(f"memo: {m.get('recommended_action')} | risk {m.get('risk_level')} | {m.get('confidence_basis')} | "
          f"cites {[r['rule_id'] for r in m.get('rules', [])]}")
    print(f"summary: {m.get('summary')}")
    for v in out["verification"]:
        mark = {"supported": "✅", "unsupported": "❓", "contradicted": "❌"}[v["verdict"]]
        print(f"  {mark} {v['method']:<14} {v['text'][:100]}")
    if args.save:
        Path("reports/examples").mkdir(parents=True, exist_ok=True)
        path = Path("reports/examples") / f"{args.message_id}.json"
        path.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float))
        print(f"saved -> {path}")


if __name__ == "__main__":
    main()