import pytest
from pydantic import ValidationError
from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copilot.schema import Memo

GOOD = {
    "case_id": "contact_cancelled_refund_guest_hinglish_01-c1",
    "summary": "After cancelling, the guest asked for a WhatsApp number and proposed taking the refund directly.",
    "evidence": [{"message_id": "contact_cancelled_refund_guest_hinglish_01-c1-t2",
                  "quote": "Refund seedha le lete", "kind": "wording"}],
    "rules": [{"rule_id": "PAY-01", "why": "Settling a refund directly is a payment outside the platform.",
               "message_ids": ["contact_cancelled_refund_guest_hinglish_01-c1-t2"]}],
    "risk_level": "medium",
    "recommended_action": "review",
    "confidence_basis": "wording_only",
}


def test_good_memo_is_valid():
    assert Memo.model_validate(GOOD).rules[0].rule_id == "PAY-01"


@pytest.mark.parametrize("change", [
    {"recommended_action": "block"},                       # never auto-block
    {"confidence_basis": "evidence_found"},                # claims hard evidence it doesn't have
    {"recommended_action": "allow"},                       # cites a broken rule but allows
    {"rules": [{"rule_id": "pay01", "why": "x", "message_ids": ["m"]}]},  # malformed rule id
])
def test_bad_memos_are_rejected(change):
    with pytest.raises(ValidationError):
        Memo.model_validate({**GOOD, **change})