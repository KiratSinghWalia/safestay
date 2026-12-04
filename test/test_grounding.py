from copilot.grounding import check_against_case
from copilot.schema import Memo
from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
MID = "contact_cancelled_refund_guest_hinglish_01-c1-t2"
CASE = {
    "case_id": "contact_cancelled_refund_guest_hinglish_01-c1",
    "messages": [{"message_id": MID, "text": "Haveli ka WhatsApp number mil sakta hai? Refund seedha le lete"}],
    "retrieved_rules": ["PAY-01", "CONTACT-02", "PHISH-01"],
}
GOOD = {
    "case_id": CASE["case_id"],
    "summary": "The guest asked for a WhatsApp number and proposed taking the refund directly.",
    "evidence": [{"message_id": MID, "quote": "Refund  seedha le lete", "kind": "wording"}],  # extra space on purpose
    "rules": [{"rule_id": "PAY-01", "why": "Direct refund = payment outside the platform.", "message_ids": [MID]}],
    "risk_level": "medium", "recommended_action": "review", "confidence_basis": "wording_only",
}


def memo(**change):
    return Memo.model_validate({**GOOD, **change})


def test_grounded_memo_has_no_problems():
    assert check_against_case(memo(), CASE) == []


def test_made_up_quote():
    m = memo(evidence=[{"message_id": MID, "quote": "send 5000 on UPI", "kind": "wording"}])
    assert any("quote" in p for p in check_against_case(m, CASE))


def test_unknown_message_id():
    m = memo(evidence=[{"message_id": "c1-t9", "quote": "Refund", "kind": "wording"}])
    assert any("not in this case" in p for p in check_against_case(m, CASE))


def test_rule_not_retrieved():
    m = memo(rules=[{"rule_id": "PAY-03", "why": "x", "message_ids": [MID]}])
    assert any("not among the retrieved" in p for p in check_against_case(m, CASE))


def test_wrong_case_id():
    assert any("case_id" in p for p in check_against_case(memo(case_id="other-c9"), CASE))
