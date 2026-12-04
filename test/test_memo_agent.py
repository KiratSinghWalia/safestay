from types import SimpleNamespace
from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import copilot.memo_agent as agent

MID = "x-c1-t2"
CASE = {
    "case_id": "x-c1", "flagged_message_id": MID,
    "messages": [{"message_id": MID, "turn_index": 2, "sender_role": "guest", "booking_status": "cancelled",
                  "language": "hinglish", "text": "Haveli ka WhatsApp number mil sakta hai? Refund seedha le lete",
                  "detector": {"label": "contact_sharing", "scam_score": 0.77,
                               "evidence": {"phones": [], "upi_ids": [], "emails": [], "urls": []}}}],
    "retrieved_rules": ["PAY-01", "CONTACT-02"],
    "rules": [{"rule_id": "PAY-01", "title": "Pay on platform", "text": "..."},
              {"rule_id": "CONTACT-02", "title": "No asking for contacts", "text": "..."}],
    "always_attached": {"id": "REVIEW-01", "title": "Human decides", "text": "..."},
}
GOOD = {"case_id": "x-c1", "summary": "Guest proposed taking the refund directly.",
        "evidence": [{"message_id": MID, "quote": "Refund seedha le lete", "kind": "wording"}],
        "rules": [{"rule_id": "PAY-01", "why": "Direct refund is off-platform payment.", "message_ids": [MID]}],
        "risk_level": "medium", "recommended_action": "review", "confidence_basis": "wording_only"}
FAKE_QUOTE = {**GOOD, "evidence": [{"message_id": MID, "quote": "send money on UPI", "kind": "wording"}]}


class FakeClient:
    """Stands in for anthropic.Anthropic: returns the given memos in order, records each request."""
    def __init__(self, *inputs):
        self.inputs, self.requests = list(inputs), []
        self.messages = self

    def create(self, **kw):
        self.requests.append(kw)
        block = SimpleNamespace(type="tool_use", id=f"t{len(self.requests)}", name=agent.TOOL_NAME,
                                input=self.inputs.pop(0))
        return SimpleNamespace(content=[block], stop_reason="tool_use")


def test_good_memo_first_try(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "CACHE_DIR", tmp_path)
    out = agent.write_memo(CASE, client=FakeClient(GOOD), model="fake")
    assert out["problems"] == [] and out["attempts"] == 1 and out["memo"]["rules"][0]["rule_id"] == "PAY-01"


def test_fake_quote_is_sent_back_and_fixed(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "CACHE_DIR", tmp_path)
    client = FakeClient(FAKE_QUOTE, GOOD)
    out = agent.write_memo(CASE, client=client, model="fake")
    assert out["attempts"] == 2 and out["problems"] == []
    feedback = client.requests[1]["messages"][-1]["content"][0]["content"]
    assert "send money on UPI" in feedback          # the LLM was told exactly what was wrong


def test_gives_up_after_max_attempts(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "CACHE_DIR", tmp_path)
    out = agent.write_memo(CASE, client=FakeClient(FAKE_QUOTE, FAKE_QUOTE, FAKE_QUOTE), model="fake")
    assert out["attempts"] == 3 and out["problems"]   # memo kept, problems reported, not hidden


def test_cache_makes_second_run_free(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "CACHE_DIR", tmp_path)
    agent.write_memo(CASE, client=FakeClient(GOOD), model="fake")
    out = agent.write_memo(CASE, client=FakeClient(), model="fake")   # empty client would crash if called
    assert out["cached"] is True


def test_tool_schema_has_no_refs():
    assert "$ref" not in str(agent.TOOL["input_schema"])