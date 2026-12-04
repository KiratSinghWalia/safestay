

from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copilot.case import build_case
from copilot.retrieve import RuleRetriever
class FakeDetector:
    def predict(self, text, sender_role, booking_status):
        ev = {"phones": [], "upi_ids": [], "emails": [], "urls": []}
        return {"label": "off_platform_payment" if "refund" in text.lower() else "legit",
                "scam_score": 0.8, "evidence": ev}


def msg(t, text, conv="x-c1", label="legit"):
    return {"message_id": f"{conv}-t{t}", "conversation_id": conv, "turn_index": t, "sender_role": "guest",
            "booking_status": "cancelled", "language": "hinglish", "text": text, "primary_label": label}


CONVS = {"x-c1": [msg(0, "hello"), msg(1, "booking cancel ho gayi"), msg(2, "original text", label="off_platform_payment"),
                  msg(3, "future message")]}


def test_case_has_history_plus_flagged_and_no_future():
    case = build_case(msg(2, "Refund seedha le lete"), CONVS, FakeDetector(), RuleRetriever())
    assert [m["turn_index"] for m in case["messages"]] == [0, 1, 2]
    assert case["messages"][-1]["text"] == "Refund seedha le lete"


def test_obfuscated_copy_uses_original_conversation():
    flagged = {**msg(2, "R e f u n d seedha"), "message_id": "x-c1-t2__spaced", "conversation_id": "x-c1__obf"}
    case = build_case(flagged, CONVS, FakeDetector(), RuleRetriever())
    assert case["case_id"] == "x-c1__obf"
    assert case["messages"][-1]["message_id"] == "x-c1-t2__spaced"
    assert len(case["messages"]) == 3


def test_labels_are_never_shown_to_the_llm():
    case = build_case(msg(2, "Refund seedha le lete"), CONVS, FakeDetector(), RuleRetriever())
    assert all("primary_label" not in m for m in case["messages"])


def test_rules_attached():
    case = build_case(msg(2, "Refund seedha le lete"), CONVS, FakeDetector(), RuleRetriever())
    assert "PAY-01" in case["retrieved_rules"]
    assert case["always_attached"]["id"] == "REVIEW-01"