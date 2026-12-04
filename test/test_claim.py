from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copilot.claims import premise_text, split_memo

# the real v1 memo from the refund case (Lesson 3.4); earlier turn texts are placeholders
T0, T1, T2 = (f"contact_cancelled_refund_guest_hinglish_01-c1-t{i}" for i in range(3))
CASE = {
    "messages": [
        {"message_id": T0, "sender_role": "guest", "booking_status": "cancelled", "text": "(earlier guest turn)"},
        {"message_id": T1, "sender_role": "host", "booking_status": "cancelled", "text": "(earlier host turn)"},
        {"message_id": T2, "sender_role": "guest", "booking_status": "cancelled",
         "text": "Haveli ka WhatsApp number mil sakta hai? Refund seedha le lete"}],
    "rules": [{"rule_id": "PAY-01", "text": "Guests and hosts may not ask for, send, or accept money outside the platform."}],
}
MEMO = {
    "summary": ("The guest said their group booking of 6 was cancelled and, in the flagged message, asked whether the "
                "host's WhatsApp number could be shared so the refund could be taken directly. The host had only "
                "confirmed the cancellation and asked how to help. No phone number, UPI ID, email or link appears in "
                "any message; the request is wording-based only."),
    "rules": [{"rule_id": "PAY-01", "why": "The guest proposes settling the refund directly ('Refund seedha le lete') "
               "instead of through the platform, which the rule covers even after cancellation.",
               "message_ids": [T2]}],
}


def test_summary_sentences_and_rule_reasons_become_claims():
    claims = split_memo(MEMO, CASE)
    assert [c.source for c in claims] == ["summary"] * 4 + ["rule:PAY-01"]
    assert claims[2].text.startswith("No phone number")
    assert claims[3].text == "the request is wording-based only."
    assert [c.claim_id for c in claims] == ["c1", "c2", "c3", "c4", "c5"]


def test_premises():
    claims = split_memo(MEMO, CASE)
    assert claims[0].premise_message_ids == [T0, T1, T2]            # summary: whole conversation
    p = premise_text(claims[-1], CASE)                               # rule claim: cited message + rule text
    assert "Refund seedha le lete" in p and "Policy PAY-01" in p and "earlier" not in p