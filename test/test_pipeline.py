import sys
import types
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import copilot.memo_agent as agent
from copilot.pipeline import Copilot
from test.test_memo_agent import FakeClient
from test.test_verify import FakeNLI

MID = "x-c1-t2"
CONVS = {"x-c1": [{"message_id": "x-c1-t0", "conversation_id": "x-c1", "turn_index": 0, "sender_role": "guest",
                   "booking_status": "cancelled", "language": "hinglish", "text": "booking cancel ho gayi"}]}
FLAGGED = {"message_id": MID, "conversation_id": "x-c1", "turn_index": 2, "sender_role": "guest",
           "booking_status": "cancelled", "language": "hinglish", "text": "Refund seedha le lete"}


class FakeDetector:
    @staticmethod
    def load():
        return FakeDetector()

    def predict(self, text, role, status):
        return {"label": "off_platform_payment", "scam_score": 0.8, "action": "review",
                "evidence": {"phones": [], "upi_ids": [], "emails": [], "urls": []}}


def test_run_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "detect.detector", types.SimpleNamespace(Detector=FakeDetector))
    monkeypatch.setattr("copilot.pipeline.load_conversations", lambda: CONVS)
    monkeypatch.setattr("copilot.pipeline.load_jsonl", lambda path: [FLAGGED])
    monkeypatch.setattr(agent, "CACHE_DIR", tmp_path)
    memo = {"case_id": "x-c1", "summary": "The guest proposed taking the refund directly.",
            "evidence": [{"message_id": MID, "quote": "Refund seedha le lete", "kind": "wording"}],
            "rules": [{"rule_id": "PAY-01", "why": "Direct refund outside the platform.", "message_ids": [MID]}],
            "risk_level": "medium", "recommended_action": "review", "confidence_basis": "wording_only",
            "open_questions": ["Did the host reply with payment details?"]}
    out = Copilot(nli=FakeNLI(), client=FakeClient(memo)).run(MID)
    assert out["problems"] == [] and out["memo"]["rules"][0]["rule_id"] == "PAY-01"
    assert {v["method"] for v in out["verification"]} == {"nli", "rule_check"}
    assert "PAY-01" in [r["rule_id"] for r in out["retrieved_rules"]]