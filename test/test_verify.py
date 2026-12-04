
from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copilot.verify import is_evidence_claim, nli_verdict, verify_memo
from test.test_claim import CASE, MEMO, T2

NO_EVIDENCE = {"phones": [], "upi_ids": [], "emails": [], "urls": []}


class FakeNLI:
    def __init__(self):
        self.pairs = []

    def predict(self, pairs):
        self.pairs += pairs
        return [{"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05} for _ in pairs]


def case_with(evidence, status="cancelled"):
    return {**CASE, "messages": [{**m, "booking_status": status, "detector": {"evidence": evidence}}
                                 for m in CASE["messages"]]}


def test_routing_catches_real_absence_claims():
    assert is_evidence_claim("No phone number, UPI ID, email or link appears in any message.")
    assert is_evidence_claim("Neither message contains a phone number, UPI ID, email, or link.")
    assert is_evidence_claim("the request is wording-based only.")


def test_routing_ignores_sentences_that_only_mention_a_link_or_email():
    # the 4 sentences that were wrongly routed in the first real run
    assert not is_evidence_claim("The host replied that the total will show on the platform, but told the guest to "
                                 "verify Aadhaar and PAN at a link, today or the date would not be held.")
    assert not is_evidence_claim("The host, on an inquiry booking (no booking confirmed yet), says the chat is buggy "
                                 "and asks the guest to email an address written in obfuscated form.")
    assert not is_evidence_claim("The guest asked whether the host's WhatsApp number could be shared.")


def test_rule_claim_uses_check_sentence_and_message_only():
    nli = FakeNLI()
    v = {x["claim_id"]: x for x in verify_memo(MEMO, case_with(NO_EVIDENCE), nli)}
    assert v["c5"]["method"] == "rule_check" and v["c5"]["verdict"] == "supported"
    premise, hypothesis = [p for p in nli.pairs if p[1] == v["c5"]["hypothesis"]][0]
    assert hypothesis.startswith("The sender asks for, offers")          # PAY-01 check sentence
    assert "Policy" not in premise and "Refund seedha" in premise          # message only, no rule text


def test_rule_at_wrong_stage_is_contradicted_without_nli():
    memo = {**MEMO, "rules": [{"rule_id": "CONTACT-02", "why": "x", "message_ids": [T2]}]}
    v = verify_memo(memo, case_with(NO_EVIDENCE, status="confirmed"), FakeNLI())
    assert v[-1]["verdict"] == "contradicted" and "stage" in v[-1]["note"]


def test_absence_claim_contradicted_when_extractor_found_something():
    v = {x["claim_id"]: x for x in verify_memo(MEMO, case_with({**NO_EVIDENCE, "phones": ["98"]}), FakeNLI())}
    assert v["c3"]["method"] == "evidence_check" and v["c3"]["verdict"] == "contradicted"


def test_threshold():
    assert nli_verdict({"entailment": 0.6, "neutral": 0.3, "contradiction": 0.1}) == "supported"
    assert nli_verdict({"entailment": 0.1, "neutral": 0.2, "contradiction": 0.7}) == "contradicted"
    assert nli_verdict({"entailment": 0.4, "neutral": 0.4, "contradiction": 0.2}) == "unsupported"